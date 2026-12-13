#include "histo_wraps.cuh"






/**
 * @brief Compare between the CUDA histogram and OpenCV calcHist
 * @param histCUDA results from cuda kernel on the host
 * @param histCV results from calcHist of opencv in the host (CV_32F)
 * @return true if all bins match
 */
bool CompareHist(const unsigned int* histCUDA, const float* histCV)
{
    for (unsigned int i = 0; i < NUM_BINS; i++)
    {
        if (histCUDA[i] != static_cast<unsigned int>(histCV[i]))
        {
            printf("Different values histCUDA[%u]=%u != histCV[%u]=%u\n",
                   i, histCUDA[i], i, (unsigned int)histCV[i]);
            return false;
        }
    }
    printf("The results are correct...\n");
    return true;
}


/**
 * @brief cuda launcher: memory management, transfer, kernel launch, optional check vs OpenCV.
 * @param h_img `cv::Mat` image in host, must be `CV_8UC1`
 * @param h_hist caller-owned output (NUM_BINS unsigned ints), or nullptr to skip copying out
 * @param THREADS_PER_BLOCK threads per block
 * @param algo_type histogram algorithm
 * @param debug compare against cv::calcHist and synchronize after the launch
 * @return true on success
 */
bool launch_histo(const cv::Mat& h_img, unsigned int* h_hist,
                  int THREADS_PER_BLOCK,
                  HistoAlgorithm algo_type,
                  bool debug)
{
    if (h_img.type() != CV_8UC1)
    {
        std::cerr << "Image type must be CV_8UC1.\n";
        return false;
    }

    // use a continuous copy if the Mat is a ROI / padded
    cv::Mat img = h_img.isContinuous() ? h_img : h_img.clone();
    const size_t IMG_SIZE = img.total();
    const size_t IMG_BYTES = IMG_SIZE * img.elemSize();
    const size_t HIST_BYTES = sizeof(unsigned int) * NUM_BINS;

    // allocate memory
    unsigned char* d_img = nullptr;
    unsigned int* d_hist = nullptr;
    unsigned int local_hist[NUM_BINS];
    unsigned int* out = h_hist ? h_hist : local_hist;

    CUDA_CHECK(cudaMalloc((void**)&d_img, IMG_BYTES));
    CUDA_CHECK(cudaMalloc((void**)&d_hist, HIST_BYTES));
    CUDA_CHECK(cudaMemset(d_hist, 0, HIST_BYTES));

    // transfer data from host to device
    CUDA_CHECK(cudaMemcpy(d_img, img.data, IMG_BYTES, cudaMemcpyHostToDevice));

    // launch kernel: the grid depends on how many elements each block covers
    dim3 NUM_THREADS(THREADS_PER_BLOCK, 1, 1);
    switch (algo_type)
    {
    case HistoAlgorithm::Naive:
    case HistoAlgorithm::Privatized:
    {
        // one element per thread
        dim3 NUM_BLOCKS((unsigned int)((IMG_SIZE + NUM_THREADS.x - 1) / NUM_THREADS.x), 1, 1);
        if (algo_type == HistoAlgorithm::Naive)
            naive_hist_kernel<<<NUM_BLOCKS, NUM_THREADS>>>(d_img, d_hist, (int)IMG_SIZE);
        else
            privat_hist_kernel<<<NUM_BLOCKS, NUM_THREADS>>>(d_img, d_hist, (int)IMG_SIZE);
        break;
    }
    case HistoAlgorithm::Contiguous:
    case HistoAlgorithm::Interleaved:
    {
        // COARSE_FACTOR elements per thread -> each block covers threads * COARSE_FACTOR elements
        size_t elemsPerBlock = (size_t)THREADS_PER_BLOCK * COARSE_FACTOR;
        dim3 NUM_BLOCKS((unsigned int)((IMG_SIZE + elemsPerBlock - 1) / elemsPerBlock), 1, 1);
        if (algo_type == HistoAlgorithm::Contiguous)
            contiguous_hist_kernel<<<NUM_BLOCKS, NUM_THREADS>>>(d_img, d_hist, (int)IMG_SIZE);
        else
            interleaved_hist_kernel<<<NUM_BLOCKS, NUM_THREADS>>>(d_img, d_hist, (int)IMG_SIZE);
        break;
    }
    default:
        std::cerr << "Algorithm not implemented yet.\n";
        cudaFree(d_img);
        cudaFree(d_hist);
        return false;
    }
    CUDA_CHECK_LAST(debug);

    // transfer results from device to host (this copy also waits for the kernel)
    CUDA_CHECK(cudaMemcpy(out, d_hist, HIST_BYTES, cudaMemcpyDeviceToHost));

    bool ok = true;
    if (debug)
    {
        cv::Mat cv_hist;
        int histSize = NUM_BINS;
        float range[] = { 0, 256 }; // the upper boundary is exclusive
        const float* histRange[] = { range };
        int channels[] = { 0 };
        cv::calcHist(&img, 1, channels, cv::Mat(), cv_hist, 1, &histSize, histRange);
        ok = CompareHist(out, cv_hist.ptr<float>());
    }

    // release memory
    CUDA_CHECK(cudaFree(d_img));
    CUDA_CHECK(cudaFree(d_hist));
    return ok;
}
