#include "prefix_scan_wraps.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>

/** @brief CPU inclusive scan, used as the reference */
static void scan_cpu(const float* in, float* out, unsigned int N)
{
    float sum = 0.0f;
    for (unsigned int i = 0; i < N; i++)
    {
        sum += in[i];
        out[i] = sum;
    }
}

/** @brief fill the input, run the GPU scan, compare with the CPU. Returns true if they match. */
static bool run_example(unsigned int N, bool ones)
{
    std::vector<float> in(N), gpu(N), cpu(N);
    for (auto& x : in) x = ones ? 1.0f : (float)(rand() % 10);   // integers: the sums are exact

    if (!prefix_scan(in.data(), gpu.data(), N)) return false;
    scan_cpu(in.data(), cpu.data(), N);

    unsigned int wrong = 0;
    for (unsigned int i = 0; i < N; i++)
        if (gpu[i] != cpu[i]) wrong++;
    printf("N = %4u  %-6s  last = %7.0f  %s\n", N, ones ? "ones" : "random", gpu[N - 1],
           wrong ? "WRONG" : "OK");
    return wrong == 0;
}

int main(int argc, char** argv)
{
    printf("Kogge-Stone inclusive scan, one block of SEGSIZE = %d threads\n", SEGSIZE);

    if (argc == 2)   // ./scan N
        return run_example(atoi(argv[1]), false) ? 0 : 1;

    // no arguments: several sizes, including N smaller than the block (zero padding)
    const unsigned int sizes[] = {1, 2, 16, 100, 255, SEGSIZE};
    bool ok = true;
    for (unsigned int N : sizes) ok &= run_example(N, true);
    for (unsigned int N : sizes) ok &= run_example(N, false);
    printf(ok ? "all OK\n" : "SOME WRONG\n");
    return ok ? 0 : 1;
}
