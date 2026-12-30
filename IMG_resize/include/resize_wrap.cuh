#pragma once
#include "resize_kernels.cuh"
#include <opencv2/opencv.hpp>
#include "cuda_utils.cuh"

enum class ResAlgo_type
{
    NEAREST,
    LINEAR,
    BICUBIC
};



/**
 * @brief resize image define and malloc the gpu matrices the following
 * method manage the communication between host and device.
 * @param src image input
 * @param (dstH, dstW) output size.
 * @param algo type of resize algorithm (defualt `NEAREST`)
 * @return dst output image after resize.
 */
cv::Mat resize_warp(cv::Mat src, int dstW, int dstH, ResAlgo_type algo = ResAlgo_type::NEAREST);
