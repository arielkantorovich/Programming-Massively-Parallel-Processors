#pragma once
#include "GEMM.cuh"
#include "cuda_utils.cuh"

/**
 * @brief C = A * B on the GPU, with host pointers in and out.
 * Allocates device memory, copies A and B, launches mm_tiled_kernel, copies C back, frees memory.
 * @param h_A input matrix M x K (host, row-major)
 * @param h_B input matrix K x N (host, row-major)
 * @param h_C output matrix M x N (host, row-major, allocated by the caller)
 * @param M,N,K matrix sizes
 */
void gemm(const float* h_A, const float* h_B, float* h_C,
          unsigned int M, unsigned int N, unsigned int K);
