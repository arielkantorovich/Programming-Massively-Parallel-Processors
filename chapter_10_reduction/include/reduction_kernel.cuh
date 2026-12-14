#pragma once
#include <cuda_runtime.h>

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
