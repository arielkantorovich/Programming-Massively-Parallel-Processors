#include "resize_wrap.cuh"


bool resize_warp(const cv::Mat& src, cv::Mat &dst, ResAlgo_type algo)
{
    int dstW = dst.cols,    dstH = dst.rows;

    if (src.empty() || dst.empty() || dst.type() != src.type() ||
    (src.type() != CV_8UC1 && src.type() != CV_8UC3))
    {
        std::cerr << "Error: need a CV_8UC1/CV_8UC3 image and a positive output size\n";
        return false;
    }
    if (algo != ResAlgo_type::NEAREST)
    {
        std::cerr << "Error: this resize algorithm is not implemented yet\n";
        return false;
    }

    // get src parameters
    int srcW = src.cols,    srcH = src.rows,   channels = src.channels();
    float Sx = (float)srcW / dstW,      Sy = (float)srcH / dstH;
    size_t srcWidthBytes = (size_t)srcW * channels * sizeof(unsigned char);
    size_t dstWidthBytes = (size_t)dstW * channels * sizeof(unsigned char);


    // allocate device memory
    unsigned char *d_src, *d_dst;
    size_t src_pitch, dst_pitch;

    CUDA_CHECK(cudaMallocPitch((void**)&d_src, &src_pitch, srcWidthBytes, srcH));
    CUDA_CHECK(cudaMallocPitch((void**)&d_dst, &dst_pitch, dstWidthBytes, dstH));

    // transfer data host to device
    CUDA_CHECK(cudaMemcpy2D(d_src, src_pitch, 
                            src.data, src.step, 
                            srcWidthBytes, srcH, 
                            cudaMemcpyHostToDevice));

    // define block and launch kernel number of bytes per row not pixel
    dim3 BLOCK(32, 8); // change from 16x16 for sectors memory L1/2 DRAM.
    int groupsPerRow = (dstW * channels + BYTES_PER_THREAD - 1) / BYTES_PER_THREAD;
    dim3 GRID((groupsPerRow + BLOCK.x - 1) / BLOCK.x, (dstH + BLOCK.y - 1) / BLOCK.y);

    switch (algo)
    {
    case ResAlgo_type::NEAREST:
        if (channels == 3)
            nearest_kernel<3><<<GRID, BLOCK>>>(d_src, src_pitch, d_dst, dst_pitch,
                                               dstW, dstH, srcW, srcH, Sx, Sy);
        else
            nearest_kernel<1><<<GRID, BLOCK>>>(d_src, src_pitch, d_dst, dst_pitch,
                                               dstW, dstH, srcW, srcH, Sx, Sy);
        break;
    default:                    break;   // LINEAR, BICUBIC: rejected above until implemented
    }

    CUDA_CHECK_LAST(true);   // also catches launch errors


    // transfer results from device to host
    CUDA_CHECK(cudaMemcpy2D(dst.data, dst.step, 
                            d_dst, dst_pitch, 
                            dstWidthBytes, dstH, 
                            cudaMemcpyDeviceToHost));

    // free gpu memory
    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFree(d_src));

    return true;
}