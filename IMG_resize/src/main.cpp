#include "resize_wrap.cuh"
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv)
{
    if (argc != 4)
    {
        std::cerr << "Usage: " << argv[0] << " <image> <width> <height>\n";
        return -1;
    }
    cv::Mat src = cv::imread(argv[1], cv::IMREAD_COLOR);
    int dstW = atoi(argv[2]), dstH = atoi(argv[3]);

    // my kernel (checks the image and the size)
    cv::Mat cudaImg = resize_warp(src, dstW, dstH, ResAlgo_type::NEAREST);
    if (cudaImg.empty()) return -1;

    // OpenCV: INTER_NEAREST_EXACT uses pixel centers, like the kernel
    cv::Mat cvImg;
    cv::resize(src, cvImg, cv::Size(dstW, dstH), 0, 0, cv::INTER_NEAREST_EXACT);

    // compare
    cv::Mat diff;
    cv::absdiff(cudaImg, cvImg, diff);
    int different = cv::countNonZero(diff.reshape(1));
    printf("%d x %d -> %d x %d: %d of %zu values differ (%.2f%%)\n", src.cols, src.rows, dstW, dstH,
           different, diff.total() * diff.channels(), 100.0 * different / (diff.total() * diff.channels()));

    cv::imwrite("result_cuda.png", cudaImg);
    cv::imwrite("result_opencv.png", cvImg);
    return 0;
}
