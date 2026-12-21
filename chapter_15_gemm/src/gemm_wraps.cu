#include "gemm_wraps.cuh"

void gemm(const float* h_A, const float* h_B, float* h_C,
          unsigned int M, unsigned int N, unsigned int K)
{
    const size_t bytesA = (size_t)M * K * sizeof(float);
    const size_t bytesB = (size_t)K * N * sizeof(float);
    const size_t bytesC = (size_t)M * N * sizeof(float);

    // device memory
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc((void**)&d_A, bytesA));
    CUDA_CHECK(cudaMalloc((void**)&d_B, bytesB));
    CUDA_CHECK(cudaMalloc((void**)&d_C, bytesC));

    // host -> device
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

    // launch: 1D grid with one block per (BM x BN) tile of C, 1D block with one thread per (tM x tN) cell
    unsigned int numBlocks = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
    mm_tiled_kernel<<<numBlocks, GEMM_THREADS>>>(d_A, d_B, d_C, M, N, K);
    cudaDeviceSynchronize();

    // device -> host
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytesC, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}
