#pragma once
#include <cuda_runtime.h>


constexpr unsigned int WARP_SIZE = 32;


__device__ __forceinline__
unsigned int warpIdx() {return threadIdx.x / WARP_SIZE;}

__device__ __forceinline__
unsigned int laneIdx() {return threadIdx.x % WARP_SIZE;}
/**
 * @brief sum of a register value across the 32 lanes of a warp (shuffle down).
 * All 32 lanes must call it. The result is valid in lane 0 only.
 */
__device__ __forceinline__
float warp_reduce_sum(float v)
{
    #pragma unroll
    for (unsigned int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

// Single-block reductions: the input must have exactly 2 * blockDim.x elements
// and blockDim.x must be a power of two. The result is written to *output.

/** @brief naive tree reduction (high control divergence), works in place on global memory */
__global__
void naive_sum_reduction_kernel(float* __restrict__ input, float* __restrict__ output);

/** @brief convergent reduction (active threads stay contiguous), works in place on global memory */
__global__
void reduce_div_reduction_sum(float* __restrict__ input, float* __restrict__ output);

/**
 * @brief shared-memory reduction. BLOCK_DIM is the number of threads per block
 * (power of two) and must equal blockDim.x at launch.
 * The definition is in reduction_kernel.cu, which instantiates the sizes 64..1024,
 * so only those sizes can be launched, e.g. smem_sum_reduction_kernel<256><<<1, 256>>>(...)
 */
template <unsigned int BLOCK_DIM>
__global__
void smem_sum_reduction_kernel(const float* __restrict__ input, float* __restrict__ output);


/**
 * @brief shared-memory loop while data crosses warps (stride >= 32), then warp 0 finishes
 * with warp_reduce_sum (shuffles, no shared memory). BLOCK_DIM >= 64, power of two.
 */
template <unsigned int BLOCK_DIM>
__global__
void warp_smem_reduction_kernel(const float* __restrict__ input, float* __restrict__ output);


template <unsigned int BLOCK_DIM>
__global__
void twoStage_warp_reduction_kernel(const float* __restrict__ input, float* __restrict__ output);
