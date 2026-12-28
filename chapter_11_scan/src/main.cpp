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

/** @brief printable name of a scan algorithm */
static const char* algo_name(ScanAlgo_type algo)
{
    switch (algo)
    {
        case ScanAlgo_type::NAIVE:       return "naive";
        case ScanAlgo_type::DOUBLE_BUFF: return "double_buff";
        case ScanAlgo_type::WARP_SCAN:   return "warp_scan";
    }
    return "unknown";
}

/** @brief fill the input, run the GPU scan, compare with the CPU. Returns true if they match. */
static bool run_example(ScanAlgo_type algo, unsigned int N, bool ones)
{
    std::vector<float> in(N), gpu(N), cpu(N);
    for (auto& x : in) x = ones ? 1.0f : (float)(rand() % 10);   // integers: the sums are exact

    if (!prefix_scan(in.data(), gpu.data(), N, algo)) return false;
    scan_cpu(in.data(), cpu.data(), N);

    unsigned int wrong = 0;
    for (unsigned int i = 0; i < N; i++)
        if (gpu[i] != cpu[i]) wrong++;
    printf("%-11s N = %4u  %-6s  last = %7.0f  %s\n", algo_name(algo),
           N, ones ? "ones" : "random", gpu[N - 1],
           wrong ? "WRONG" : "OK");
    return wrong == 0;
}

int main(int argc, char** argv)
{
    printf("Kogge-Stone inclusive scan (naive, double buffer, warp scan), one block of SEGSIZE = %d threads\n", SEGSIZE);
    const ScanAlgo_type algos[] = {ScanAlgo_type::NAIVE, ScanAlgo_type::DOUBLE_BUFF, ScanAlgo_type::WARP_SCAN};

    if (argc == 2)   // ./scan N : both kernels on one size
    {
        bool ok = true;
        for (ScanAlgo_type a : algos) ok &= run_example(a, atoi(argv[1]), false);
        return ok ? 0 : 1;
    }

    // no arguments: several sizes, including N smaller than the block (zero padding)
    const unsigned int sizes[] = {1, 2, 16, 100, 255, SEGSIZE};
    bool ok = true;
    for (ScanAlgo_type a : algos)
    {
        for (unsigned int N : sizes) ok &= run_example(a, N, true);
        for (unsigned int N : sizes) ok &= run_example(a, N, false);
    }
    printf(ok ? "all OK\n" : "SOME WRONG\n");
    return ok ? 0 : 1;
}
