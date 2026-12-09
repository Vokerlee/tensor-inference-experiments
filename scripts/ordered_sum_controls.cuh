// Ordered-sum benchmark controls; these are host GPU operations, not NPU timing.
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

void checked(cudaError_t status)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

template<class I>
struct Full {
    using Integer = I;
    I d[2], lo[2], hi[2];

    __device__ I delta(unsigned s) const { return d[s]; }

    __device__ I low(unsigned s) const { return lo[s]; }

    __device__ I high(unsigned s) const { return hi[s]; }

    __device__ static Full make(I d0, I d1, I l0, I l1, I h0, I h1)
    {
        return {
            {d0, d1},
            {l0, l1},
            {h0, h1}
        };
    }

    __device__ Full partner(unsigned mask, unsigned distance, unsigned width) const
    {
        Full result;
#pragma unroll
        for (unsigned s = 0; s < 2; ++s) {
            result.d[s] = __shfl_down_sync(mask, d[s], distance, width);
            result.lo[s] = __shfl_down_sync(mask, lo[s], distance, width);
            result.hi[s] = __shfl_down_sync(mask, hi[s], distance, width);
        }
        return result;
    }
};

struct Packed {
    using Integer = int;
    int d0, l0, h0, differences;

    __device__ int difference(unsigned field) const { return ((differences >> field) & 3) - 1; }

    __device__ int delta(unsigned s) const { return d0 + (s ? difference(0) : 0); }

    __device__ int low(unsigned s) const { return l0 + (s ? difference(2) : 0); }

    __device__ int high(unsigned s) const { return h0 + (s ? difference(4) : 0); }

    __device__ static Packed make(int d0, int d1, int l0, int l1, int h0, int h1)
    {
        return {d0, l0, h0, (d1 - d0 + 1) | ((l1 - l0 + 1) << 2) | ((h1 - h0 + 1) << 4)};
    }

    __device__ Packed partner(unsigned mask, unsigned distance, unsigned width) const
    {
        return {__shfl_down_sync(mask, d0, distance, width),
            __shfl_down_sync(mask, l0, distance, width),
            __shfl_down_sync(mask, h0, distance, width),
            __shfl_down_sync(mask, differences, distance, width)};
    }
};

static_assert(sizeof(Packed) == 16 && sizeof(Full<int>) == 24 && sizeof(Full<long long>) == 48);

template<class N>
__device__ N combine(const N& a, const N& b)
{
    using I = typename N::Integer;
    I d[2], low[2], high[2];
#pragma unroll
    for (unsigned s = 0; s < 2; ++s) {
        I change = a.delta(s);
        unsigned next = s ^ (static_cast<unsigned>(change) & 1U);
        d[s] = change + b.delta(next);
        I l = change + b.low(next), h = change + b.high(next);
        low[s] = a.low(s) < l ? a.low(s) : l;
        high[s] = a.high(s) > h ? a.high(s) : h;
    }
    return N::make(d[0], d[1], low[0], low[1], high[0], high[1]);
}

template<class N>
__device__ N make_leaf(unsigned raw, int unit, bool& valid)
{
    unsigned e = (raw >> 23) & 255U;
    unsigned m = (raw & 0x7fffffU) | (e ? 0x800000U : 0);
    valid = e != 255;
    int whole = 0, comparison = -1;
    if (valid && m) {
        bool negative = raw >> 31;
        int shift = (e ? static_cast<int>(e) - 150 : -149) - unit;
        if (shift >= 0) {
            if (shift >= 24 || (static_cast<unsigned long long>(m) << shift) >= 0x800000ULL) {
                valid = false;
            } else {
                whole = static_cast<int>(m << shift);
                whole = negative ? -whole : whole;
            }
        } else if (-shift < 25) {
            unsigned right = -shift, denominator = 1U << right;
            unsigned remainder = m & (denominator - 1);
            whole = static_cast<int>(m >> right);
            whole = negative ? -whole - (remainder != 0) : whole;
            unsigned fraction = negative && remainder ? denominator - remainder : remainder;
            comparison = fraction * 2 > denominator ? 1 : (fraction * 2 == denominator ? 0 : -1);
        }
    }
    int d0 = whole + (comparison > 0 || (comparison == 0 && (static_cast<unsigned>(whole) & 1U)));
    int d1 =
        whole + (comparison > 0 || (comparison == 0 && ((static_cast<unsigned>(whole) + 1) & 1U)));
    valid &= d0 > -0x800000 && d0 < 0x800000 && d1 > -0x800000 && d1 < 0x800000;
    return N::make(d0, d1, d0, d1, d0, d1);
}

template<bool Transposed>
__global__ void direct(const float* input, float* output, unsigned count)
{
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    float state = 0;
    for (unsigned k = 0; k < 256; ++k) {
        state = __fadd_rn(state, input[Transposed ? k * count + index : index * 256 + k]);
    }
    output[index] = state;
}

template<unsigned Width, class N, bool Attempt>
__global__ void grouped(const float* input, float* output, unsigned count)
{
    __shared__ float staging[128];
    unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) / Width;
    unsigned lane = threadIdx.x % Width;
    if (index >= count) {
        return;
    }
    unsigned mask = Width == 32 ? 0xffffffffU : (0xffffU << (threadIdx.x & 16U));
    unsigned state = 0;
    for (unsigned offset = 0; offset < 256; offset += Width) {
        float term = input[index * 256 + offset + lane];
        bool accepted = false;
        if constexpr (Attempt) {
            unsigned e = (state >> 23) & 255U;
            if (e != 0 && e != 255) {
                bool valid;
                N node = make_leaf<N>(__float_as_uint(term) ^ (state & 0x80000000U),
                    static_cast<int>(e) - 150, valid);
                if (__all_sync(mask, valid)) {
#pragma unroll
                    for (unsigned distance = 1; distance < Width; distance *= 2) {
                        N other = node.partner(mask, distance, Width);
                        if ((lane & (2 * distance - 1)) == 0) {
                            node = combine(node, other);
                        }
                    }
                    if (lane == 0) {
                        int n = 0x800000 + (state & 0x7fffffU);
                        unsigned parity = n & 1U;
                        // Compare before adding n, avoiding even theoretical
                        // growth in guard scratch when a larger K is introduced.
                        accepted =
                            node.low(parity) > 0x800000 - n && node.high(parity) < 0x1000000 - n;
                        if (accepted) {
                            state = (state & 0xff800000U) |
                                static_cast<unsigned>(n + node.delta(parity) - 0x800000);
                        }
                    }
                    accepted = __shfl_sync(mask, static_cast<int>(accepted), 0, Width);
                }
            }
        }
        if (!accepted) {
            staging[threadIdx.x] = term;
            __syncwarp(mask);
            if (lane == 0) {
                float current = __uint_as_float(state);
#pragma unroll
                for (unsigned k = 0; k < Width; ++k) {
                    current = __fadd_rn(current, staging[threadIdx.x + k]);
                }
                state = __float_as_uint(current);
            }
        }
        state = __shfl_sync(mask, state, 0, Width);
    }
    if (lane == 0) {
        output[index] = __uint_as_float(state);
    }
}
