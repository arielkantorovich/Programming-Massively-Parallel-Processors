#include "histo_kernels.cuh"
#include "histo_wraps.cuh"


int main(int argc, char** argv)
{
    if (argc != 3)
    {
        std::cerr << "Calling must be : ./<exe> <ImagePath> <algoType: 0=Naive 1=Privatized>" << std::endl;
        return -1;
    }

    // read image input
    const char* IMG_PATH = argv[1];
    cv::Mat h_img = cv::imread(IMG_PATH, cv::IMREAD_GRAYSCALE);
    if (h_img.empty())
    {
        std::cerr << "Img is empty, can be error in image path..." << std::endl;
        return -1;
    }

    int algo = atoi(argv[2]);
    if (algo < 0 || algo > static_cast<int>(HistoAlgorithm::Aggregated))
    {
        std::cerr << "Unknown algorithm type: " << algo << std::endl;
        return -1;
    }
    HistoAlgorithm algo_type = static_cast<HistoAlgorithm>(algo);

    unsigned int h_hist[NUM_BINS];
    bool ok = launch_histo(h_img, h_hist, 256, algo_type, true);
    return ok ? 0 : 1;
}
