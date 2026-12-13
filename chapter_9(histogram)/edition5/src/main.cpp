#include "histo_kernels.cuh"
#include "histo_wraps.cuh"
#include <string>

static const char* algo_name(HistoAlgorithm a)
{
    switch (a)
    {
    case HistoAlgorithm::Naive:      return "naive";
    case HistoAlgorithm::Privatized: return "privatized";
    case HistoAlgorithm::Contiguous: return "contiguous";
    case HistoAlgorithm::Interleaved: return "interleaved";
    case HistoAlgorithm::Aggregated: return "aggregated";
    }
    return "unknown";
}

static bool parse_algo(const std::string& s, HistoAlgorithm& out)
{
    for (int i = 0; i <= static_cast<int>(HistoAlgorithm::Aggregated); i++)
    {
        HistoAlgorithm a = static_cast<HistoAlgorithm>(i);
        if (s == algo_name(a) || s == std::to_string(i))
        {
            out = a;
            return true;
        }
    }
    return false;
}

static void usage(const char* exe)
{
    std::cerr << "Usage: " << exe << " <ImagePath> <algo|all> [threadsPerBlock=256] [debug=1] [iters=0]\n"
              << "  algo: 0|naive  1|privatized  2|contiguous  3|interleaved  4|aggregated\n"
              << "  all : run every implemented algorithm\n"
              << "  iters>0 measures the average kernel time with cudaEvent (after 3 warmup launches)\n"
              << "  debug=1 compares with cv::calcHist and synchronizes after the launch\n";
}

int main(int argc, char** argv)
{
    if (argc < 3 || argc > 6)
    {
        usage(argv[0]);
        return -1;
    }

    // read image input
    cv::Mat h_img = cv::imread(argv[1], cv::IMREAD_GRAYSCALE);
    if (h_img.empty())
    {
        std::cerr << "Img is empty, can be error in image path..." << std::endl;
        return -1;
    }

    int threads = (argc >= 4) ? atoi(argv[3]) : 256;
    if (threads <= 0 || threads > 1024 || threads % 32 != 0)
    {
        std::cerr << "threadsPerBlock must be a multiple of 32 in [32, 1024]" << std::endl;
        return -1;
    }
    bool debug = (argc >= 5) ? (atoi(argv[4]) != 0) : true;

    int iters = (argc >= 6) ? atoi(argv[5]) : 0;

    unsigned int h_hist[NUM_BINS];
    std::string arg = argv[2];

    if (arg == "all")
    {
        bool allOk = true;
        const HistoAlgorithm implemented[] = {HistoAlgorithm::Naive,
                                              HistoAlgorithm::Privatized,
                                              HistoAlgorithm::Contiguous,
                                              HistoAlgorithm::Interleaved,
                                              HistoAlgorithm::Aggregated};
        for (HistoAlgorithm a : implemented)
        {
            std::cout << "[" << algo_name(a) << "] ";
            allOk &= launch_histo(h_img, h_hist, threads, a, debug, iters);
        }
        return allOk ? 0 : 1;
    }

    HistoAlgorithm algo_type;
    if (!parse_algo(arg, algo_type))
    {
        std::cerr << "Unknown algorithm: " << arg << std::endl;
        usage(argv[0]);
        return -1;
    }

    std::cout << "[" << algo_name(algo_type) << "] ";
    return launch_histo(h_img, h_hist, threads, algo_type, debug, iters) ? 0 : 1;
}
