#pragma once
#include "GEMM.cuh"
#include "cuda_utils.cuh"

/** @brief which GEMM kernel to run */
enum class GemmKernel {
    Tiled,       // mm_tiled_kernel: contiguous tM x tN cell per thread, float4 store
    Coalesced    // mm_coalesced_kernel: 15.5 layout, 4x4 sub-tiles per lane, coalesced float4 store
};

/**
 * @brief C = A * B on the GPU, with host pointers in and out.
 * Allocates device memory, copies A and B, launches the kernel, copies C back, frees memory.
 * @param h_A input matrix M x K (host, row-major)
 * @param h_B input matrix K x N (host, row-major)
 * @param h_C output matrix M x N (host, row-major, allocated by the caller)
 * @param M,N,K matrix sizes
 * @param kernel which kernel to use (default: Tiled, which measured faster on the RTX 2050, see README)
 */
void gemm(const float* h_A, const float* h_B, float* h_C,
          unsigned int M, unsigned int N, unsigned int K,
          GemmKernel kernel = GemmKernel::Tiled);

/**
 * @brief average kernel time in ms (3 warmup launches, then `iters` timed launches) for random
 * M x K and K x N matrices. Only the kernel is timed, not the copies.
 */
float gemm_time_ms(unsigned int M, unsigned int N, unsigned int K, GemmKernel kernel, int iters = 20);
