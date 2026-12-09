#pragma once

#include "ordered_sum_controls.cuh"

__global__ void prefix_tie_mask(const float* input, float* output, unsigned count,
    unsigned* admission_masks)
{
    __shared__ float staging[128];
    unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    unsigned lane = threadIdx.x & 31;
    if (index >= count) {
        return;
    }
    constexpr unsigned mask = 0xffffffffU;
    unsigned state = 0, admissions = 0;
    for (unsigned offset = 0; offset < 256; offset += 32) {
        float term = input[index * 256 + offset + lane];
        unsigned exponent = (state >> 23) & 255U;
        bool accepted = false;
        if (exponent != 0 && exponent != 255) {
            bool valid;
            auto leaf = make_leaf<Full<int>>(__float_as_uint(term) ^ (state & 0x80000000U),
                static_cast<int>(exponent) - 150, valid);
            if (__all_sync(mask, valid)) {
                int base = min(leaf.d[0], leaf.d[1]);
                bool tie = leaf.d[0] != leaf.d[1];
                int prefix = base;
                for (unsigned distance = 1; distance < 32; distance *= 2) {
                    int earlier = __shfl_up_sync(mask, prefix, distance);
                    if (lane >= distance) {
                        prefix += earlier;
                    }
                }
                unsigned ties = __ballot_sync(mask, tie);
                unsigned odd_ties = __ballot_sync(mask, tie && (prefix & 1));
                unsigned earlier_ties = ties & ((1U << lane) - 1);
                unsigned initial_code = 0x800000U | (state & 0x7fffffU);
                unsigned previous_parity = earlier_ties
                    ? ((odd_ties >> (31 - __clz(earlier_ties))) & 1U)
                    : initial_code & 1U;
                bool bump = tie && (previous_parity != (static_cast<unsigned>(prefix) & 1U));
                unsigned bumps = __ballot_sync(mask, bump);
                unsigned through_lane = lane == 31 ? mask : ((1U << (lane + 1)) - 1);
                int code = static_cast<int>(initial_code) + prefix + __popc(bumps & through_lane);
                accepted = __all_sync(mask, code > 0x800000 && code < 0x1000000);
                if (accepted) {
                    unsigned final_code = __shfl_sync(mask, static_cast<unsigned>(code), 31);
                    state = (state & 0xff800000U) | (final_code - 0x800000U);
                    admissions |= 1U << (offset / 32);
                }
            }
        }
        if (!accepted) {
            staging[threadIdx.x] = term;
            __syncwarp(mask);
            if (lane == 0) {
                float current = __uint_as_float(state);
#pragma unroll
                for (unsigned k = 0; k < 32; ++k) {
                    current = __fadd_rn(current, staging[threadIdx.x + k]);
                }
                state = __float_as_uint(current);
            }
        }
        state = __shfl_sync(mask, state, 0);
    }
    if (lane == 0) {
        output[index] = __uint_as_float(state);
        if (admission_masks) {
            admission_masks[index] = admissions;
        }
    }
}
