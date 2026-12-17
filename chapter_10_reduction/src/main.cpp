#include "reduction_wraps.cuh"
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

static bool parse_algo(const std::string& s, ReductionAlgorithm& out)
{
    for (int i = 0; i < NUM_REDUCTION_ALGORITHMS; i++)
    {
        ReductionAlgorithm a = static_cast<ReductionAlgorithm>(i);
        if (s == to_string(a) || s == std::to_string(i)) { out = a; return true; }
    }
    return false;
}

static void usage(const char* exe)
{
    std::cerr << "Usage: " << exe << " <N> <algo|all> [threads=256] [iters=50] [debug=1]\n"
              << "  N      number of floats. The single-block kernels need N == 2 * threads.\n"
              << "  algo   0|naive 1|convergent 2|smem 3|warp_smem 4|two_stage (single block)\n"
              << "         5|segment 6|coarse (any N, multi-block)   or 'all' (every applicable one)\n"
              << "  threads  64, 128, 256, 512 or 1024\n"
              << "  iters  > 0 times the kernel with cudaEvent (3 warmup launches, then the average)\n"
              << "  debug  1 compares with the CPU sum\n"
              << "Examples:\n"
              << "  " << exe << " 512 all 256          # all 7 kernels, one block (N = 2 * 256)\n"
              << "  " << exe << " 16777216 all 256     # only the multi-block kernels apply\n";
}

int main(int argc, char** argv)
{
    if (argc < 3 || argc > 6) { usage(argv[0]); return -1; }

    size_t N = std::strtoull(argv[1], nullptr, 10);
    int threads = (argc >= 4) ? atoi(argv[3]) : 256;
    int iters   = (argc >= 5) ? atoi(argv[4]) : 50;
    bool debug  = (argc >= 6) ? (atoi(argv[5]) != 0) : true;
    std::string arg = argv[2];

    if (N == 0 || N >= (1ull << 31))
    {
        std::cerr << "N must be in [1, 2^31)\n";
        return -1;
    }
    if (threads < 64 || threads > 1024 || (threads & (threads - 1)) != 0)
    {
        std::cerr << "threads must be 64, 128, 256, 512 or 1024\n";
        return -1;
    }

    std::vector<ReductionAlgorithm> algos;
    if (arg == "all")
    {
        for (int i = 0; i < NUM_REDUCTION_ALGORITHMS; i++) algos.push_back(static_cast<ReductionAlgorithm>(i));
    }
    else
    {
        ReductionAlgorithm a;
        if (!parse_algo(arg, a)) { std::cerr << "Unknown algorithm: " << arg << "\n"; usage(argv[0]); return -1; }
        algos.push_back(a);
    }

    // integer-valued input in [0, 9]: exact partial sums, easy to verify
    std::vector<float> h_in(N);
    for (size_t i = 0; i < N; i++) h_in[i] = (float)(rand() % 10);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int memClockKHz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, 0));
    double peak = 2.0 * memClockKHz * 1e3 * (prop.memoryBusWidth / 8.0) / 1e9;   // GB/s (DDR)
    printf("GPU: %s | N = %zu (%.1f MB) | threads = %d | COARSE_FACTOR = %u | peak DRAM bandwidth ~ %.0f GB/s\n",
           prop.name, N, N * sizeof(float) / 1e6, threads, COARSE_FACTOR, peak);
    printf("%-11s %8s %10s %9s %7s  %s\n", "algorithm", "blocks", "avg ms", "GB/s", "%peak", "result");

    bool allOk = true;
    for (ReductionAlgorithm a : algos)
    {
        ReductionResult r = run_reduction(h_in.data(), N, a, threads, iters, debug);
        if (!r.supported)
        {
            printf("%-11s %8s %10s %9s %7s  skipped (single block needs N == 2 * threads = %d)\n",
                   to_string(a), "-", "-", "-", "-", 2 * threads);
            if (algos.size() == 1) allOk = false;   // an explicitly requested algorithm could not run
            continue;
        }
        const char* status = !debug ? "(not checked)" : (r.correct ? "OK" : "WRONG");
        if (debug && !r.correct) allOk = false;
        if (iters > 0)
            printf("%-11s %8u %10.4f %9.1f %6.1f%%  %s  sum=%.0f\n", to_string(a), r.blocks, r.avg_ms,
                   r.gbps, 100.0 * r.gbps / peak, status, r.value);
        else
            printf("%-11s %8u %10s %9s %7s  %s  sum=%.0f\n", to_string(a), r.blocks, "-", "-", "-", status, r.value);
    }
    return allOk ? 0 : 1;
}
