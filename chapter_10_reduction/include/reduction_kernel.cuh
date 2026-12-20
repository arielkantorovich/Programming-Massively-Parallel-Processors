#pragma once
#include <cuda_runtime.h>

constexpr unsigned int WARP_SIZE = 32;
constexpr unsigned int COARSE_FACTOR = 32;

/**
 * @brief return warpIdx per Block
 */
__device__ __forceinline__
unsigned int warpIdx() {return threadIdx.x / WARP_SIZE;}

/**
 * @brief return lane idx per warp
 */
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

/**
 * @brief max of a register value across the 32 lanes of a warp (shuffle down).
 * All 32 lanes must call it. The result is valid in lane 0 only.
 */
__device__ __forceinline__
float warp_reduce_max(float v)
{
    #pragma unroll
    for (unsigned int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    return v;
}

/**
 * @brief atomic max for floats (CUDA only provides atomicMax for integers).
 * Compare-and-swap loop on the bit pattern: it only writes while `value` is larger,
 * so it is correct for negative numbers too. NaN inputs are ignored.
 */
__device__ __forceinline__
float atomicMaxFloat(float* addr, float value)
{
    int* a = reinterpret_cast<int*>(addr);
    int old = *a, assumed;
    while (value > __int_as_float(old))
    {
        assumed = old;
        old = atomicCAS(a, assumed, __float_as_int(value));
        if (old == assumed) break;
    }
    return __int_as_float(old);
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


/**
 * @brief two-stage warp reduction (single block). Stage 1: each warp reduces its values with
 * shuffles. Stage 2: warp 0 reduces the per-warp sums kept in shared memory.
 * The input must have exactly 2 * BLOCK_DIM elements. BLOCK_DIM must be a power of two, >= 32,
 * and must equal blockDim.x at launch (grid of 1 block).
 * @param input device array of 2 * BLOCK_DIM floats
 * @param output device scalar, overwritten with the sum
 */
template <unsigned int BLOCK_DIM>
__global__
void twoStage_warp_reduction_kernel(const float* __restrict__ input, float* __restrict__ output);


/**
 * @brief general array sum for any N: each block reduces a segment of 2 * BLOCK_DIM elements
 * with the two-stage warp technique, then thread 0 of the block adds its result to *output
 * with one atomicAdd. Elements past N count as 0.
 * @param input device array of N floats
 * @param output device scalar. It is accumulated into, so set it to 0 before every launch
 *        (cudaMemset(d_out, 0, sizeof(float))). The float sum order across blocks varies,
 *        so the last digits can differ between runs.
 * @param N number of elements
 * Launch: blocks = ceil(N / (2 * BLOCK_DIM)), threads = BLOCK_DIM.
 */
template <unsigned int BLOCK_DIM>
__global__
void segment_warp_reduction_kernel(const float* __restrict__ input, float* __restrict__ output, unsigned int N);



/**
 * @brief general array sum for any N: each block reduces a segment of 2 * BLOCK_DIM * COARSE_FACTOR elements
 * with the two-stage warp technique, then thread 0 of the block adds its result to *output
 * with one atomicAdd. Elements past N count as 0.
 * @param input device array of N floats
 * @param output device scalar. It is accumulated into, so set it to 0 before every launch
 *        (cudaMemset(d_out, 0, sizeof(float))). The float sum order across blocks varies,
 *        so the last digits can differ between runs.
 * @param N number of elements
 * Launch: blocks = ceil(N / (2 * BLOCK_DIM * COARSE_FACTOR)), threads = BLOCK_DIM.
 */
template <unsigned int BLOCK_DIM>
__global__ 
void coarse_sum_reduction_kernel(const float* __restrict__ input,
                                float* __restrict__ output, 
                                unsigned int N);


/**
 * @brief general array MAX for any N, same structure as coarse_sum_reduction_kernel: each block
 * reduces a segment of 2 * BLOCK_DIM * COARSE_FACTOR elements (thread-level max in a register,
 * warp shuffles, per-warp maxima in shared memory), then one atomicMaxFloat per block.
 * Elements past N count as -INFINITY (the identity of max).
 * @param input device array of N floats
 * @param output device scalar. It is updated with a max, so set it to -INFINITY before every
 *        launch (copy -INFINITY to it; cudaMemset(0) is WRONG for max, it would make 0 the floor).
 * @param N number of elements (N >= 1)
 * Launch: blocks = ceil(N / (2 * BLOCK_DIM * COARSE_FACTOR)), threads = BLOCK_DIM.
 */
template <unsigned int BLOCK_DIM>
__global__
void coarse_max_reduction_kernel(const float* __restrict__ input,
                                 float* __restrict__ output,
                                 unsigned int N);
