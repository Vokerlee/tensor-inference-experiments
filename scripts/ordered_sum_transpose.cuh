#pragma once

#include <cuda_runtime.h>

__global__ void transpose_ordered_input(const float* source, float* destination, unsigned count)
{
    __shared__ float tile[32][33];
    unsigned x = blockIdx.x * 32 + threadIdx.x;
    unsigned y = blockIdx.y * 32 + threadIdx.y;
#pragma unroll
    for (unsigned offset = 0; offset < 32; offset += 8) {
        if (x < 256 && y + offset < count) {
            tile[threadIdx.y + offset][threadIdx.x] = source[(y + offset) * 256 + x];
        }
    }
    __syncthreads();
    x = blockIdx.y * 32 + threadIdx.x;
    y = blockIdx.x * 32 + threadIdx.y;
#pragma unroll
    for (unsigned offset = 0; offset < 32; offset += 8) {
        if (x < count && y + offset < 256) {
            destination[(y + offset) * count + x] = tile[threadIdx.x][threadIdx.y + offset];
        }
    }
}
