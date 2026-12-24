#include "gemm_wraps.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

/** @brief random A and B, run both GPU kernels, compare each with the CPU. Returns true if both match. */
static bool run_example(unsigned int M, unsigned int N, unsigned int K)
{
    std::vector<float> A((size_t)M * K), B((size_t)K * N), C_gpu((size_t)M * N), C_cpu((size_t)M * N);
    for (auto& x : A) x = (float)(rand() % 2001 - 1000) / 1000.0f;    // values in [-1, 1]
    for (auto& x : B) x = (float)(rand() % 2001 - 1000) / 1000.0f;
    gemm_cpu(A.data(), B.data(), C_cpu.data(), M, N, K);

    printf("%5u x %5u x %5u", M, N, K);
    bool ok = true;
    for (GemmKernel kernel : {GemmKernel::Tiled, GemmKernel::Coalesced})
    {
        gemm(A.data(), B.data(), C_gpu.data(), M, N, K, kernel);
        double max_err = 0.0;
        for (size_t i = 0; i < C_gpu.size(); i++) max_err = std::fmax(max_err, std::fabs(C_gpu[i] - C_cpu[i]));
        bool good = max_err < 1e-4 * K;
        ok &= good;
        printf("   %-9s max error %.2e %s", kernel == GemmKernel::Tiled ? "tiled" : "coalesced", max_err, good ? "OK" : "WRONG");
    }
    printf("\n");
    return ok;
}

/** @brief time both kernels on one size and print GFLOP/s */
static void compare(unsigned int M, unsigned int N, unsigned int K)
{
    double flop = 2.0 * M * N * K;
    float t = gemm_time_ms(M, N, K, GemmKernel::Tiled);
    float c = gemm_time_ms(M, N, K, GemmKernel::Coalesced);
    printf("%5u x %5u x %5u   tiled %8.3f ms (%7.1f GFLOP/s)   coalesced %8.3f ms (%7.1f GFLOP/s)\n",
           M, N, K, t, flop / (t * 1e6), c, flop / (c * 1e6));
}

int main(int argc, char** argv)
{
    printf("tile BM=%d BN=%d BK=%d, thread cell tM=%d tN=%d, %d threads per block, warp tile %d x %d\n",
           BM, BN, BK, tM, tN, GEMM_THREADS, WM, WN);

    if (argc == 5 && strcmp(argv[4], "compare") == 0)   // ./gemm M N K compare
    {
        compare(atoi(argv[1]), atoi(argv[2]), atoi(argv[3]));
        return 0;
    }
    if (argc == 4)                                      // ./gemm M N K
        return run_example(atoi(argv[1]), atoi(argv[2]), atoi(argv[3])) ? 0 : 1;

    // no arguments: several examples, including sizes that are not a multiple of the tile or of 4
    const unsigned int shapes[][3] = {{64, 64, 64}, {100, 130, 70}, {256, 64, 16}, {257, 65, 17},
                                      {129, 131, 33}, {500, 600, 700}, {1000, 1, 300}, {1, 1000, 300}};
    bool ok = true;
    for (auto& s : shapes) ok &= run_example(s[0], s[1], s[2]);
    printf(ok ? "all OK\n" : "SOME WRONG\n");
    return ok ? 0 : 1;
}
