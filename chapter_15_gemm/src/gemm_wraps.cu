#include "gemm_wraps.cuh"
#include <cstdlib>
#include <vector>

/** @brief launch the chosen kernel: 1D grid with one block per (BM x BN) tile of C, 1D block */
static void launch(GemmKernel kernel, const float* d_A, const float* d_B, float* d_C,
                   unsigned int M, unsigned int N, unsigned int K)
{
    unsigned int numBlocks = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
    if (kernel == GemmKernel::Tiled)
        mm_tiled_kernel<<<numBlocks, GEMM_THREADS>>>(d_A, d_B, d_C, M, N, K);
    else
        mm_coalesced_kernel<<<numBlocks, GEMM_THREADS>>>(d_A, d_B, d_C, M, N, K);
}

void gemm(const float* h_A, const float* h_B, float* h_C,
          unsigned int M, unsigned int N, unsigned int K, GemmKernel kernel)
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

    launch(kernel, d_A, d_B, d_C, M, N, K);
    CUDA_CHECK_LAST(true);

    // device -> host
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytesC, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

float gemm_time_ms(unsigned int M, unsigned int N, unsigned int K, GemmKernel kernel, int iters)
{
    std::vector<float> A((size_t)M * K), B((size_t)K * N);
    for (auto& x : A) x = (float)(rand() % 2001 - 1000) / 1000.0f;
    for (auto& x : B) x = (float)(rand() % 2001 - 1000) / 1000.0f;

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc((void**)&d_A, A.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_B, B.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_C, (size_t)M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A, A.data(), A.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice));

    for (int i = 0; i < 3; i++) launch(kernel, d_A, d_B, d_C, M, N, K);   // warmup
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < iters; i++) launch(kernel, d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    CUDA_CHECK_LAST(false);
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    return ms / iters;
}
