#include "gemm_wraps.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

/** @brief simple CPU matrix multiplication, used as the reference */
static void gemm_cpu(const float* A, const float* B, float* C, unsigned int M, unsigned int N, unsigned int K)
{
    for (unsigned int r = 0; r < M; r++)
        for (unsigned int c = 0; c < N; c++)
        {
            double sum = 0.0;
            for (unsigned int k = 0; k < K; k++) sum += (double)A[r * K + k] * B[k * N + c];
            C[r * N + c] = (float)sum;
        }
}

/** @brief random A and B, run the GPU gemm, compare with the CPU. Returns true if they match. */
static bool run_example(unsigned int M, unsigned int N, unsigned int K)
{
    std::vector<float> A(M * K), B(K * N), C_gpu(M * N), C_cpu(M * N);
    for (auto& x : A) x = (float)(rand() % 2001 - 1000) / 1000.0f;    // values in [-1, 1]
    for (auto& x : B) x = (float)(rand() % 2001 - 1000) / 1000.0f;

    gemm(A.data(), B.data(), C_gpu.data(), M, N, K);
    gemm_cpu(A.data(), B.data(), C_cpu.data(), M, N, K);

    double max_err = 0.0;
    for (size_t i = 0; i < C_gpu.size(); i++) max_err = std::fmax(max_err, std::fabs(C_gpu[i] - C_cpu[i]));
    bool ok = max_err < 1e-4 * K;
    printf("%5u x %5u x %5u   max error %.2e   %s\n", M, N, K, max_err, ok ? "OK" : "WRONG");
    return ok;
}

int main(int argc, char** argv)
{
    printf("tile BM=%d BN=%d BK=%d, thread cell tM=%d tN=%d, %d threads per block\n",
           BM, BN, BK, tM, tN, GEMM_THREADS);

    if (argc == 4)   // ./gemm M N K
        return run_example(atoi(argv[1]), atoi(argv[2]), atoi(argv[3])) ? 0 : 1;

    // no arguments: several examples, including sizes that are not a multiple of the tile
    const unsigned int shapes[][3] = {{64, 64, 64}, {100, 130, 70}, {256, 64, 16}, {257, 65, 17},
                                      {500, 600, 700}, {1000, 1, 300}, {1, 1000, 300}};
    bool ok = true;
    for (auto& s : shapes) ok &= run_example(s[0], s[1], s[2]);
    printf(ok ? "all OK\n" : "SOME WRONG\n");
    return ok ? 0 : 1;
}
