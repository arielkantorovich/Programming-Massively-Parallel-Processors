#include "resize_wrap.cuh"
#include "pinned_image.cuh"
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
    if (src.empty() || dstW <= 0 || dstH <= 0)
    {
        std::cerr << "Error: can't read the image, or the size is not valid\n";
        return -1;
    }
    PinnedImage cudaImg(dstH, dstW, src.type());
    bool ok = resize_warp(src, cudaImg.mat, ResAlgo_type::NEAREST);
    if (!ok) return -1;

    // OpenCV: INTER_NEAREST_EXACT uses pixel centers, like the kernel
    cv::Mat cvImg;
    cv::resize(src, cvImg, cv::Size(dstW, dstH), 0, 0, cv::INTER_NEAREST_EXACT);

    // compare
    cv::Mat diff;
    cv::absdiff(cudaImg.mat, cvImg, diff);
    int different = cv::countNonZero(diff.reshape(1));
    printf("%d x %d -> %d x %d: %d of %zu values differ (%.2f%%)\n", src.cols, src.rows, dstW, dstH,
           different, diff.total() * diff.channels(), 100.0 * different / (diff.total() * diff.channels()));

    cv::imwrite("result_cuda.png", cudaImg.mat);
    cv::imwrite("result_opencv.png", cvImg);

    // release host memory
    cudaImg.pinned_release();
    cvImg.release();
    src.release();
    return 0;
}
