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
 * method manage the communication between host and device write on dst.
 * @param src image input
 * @param (dstH, dstW) output size.
 * @param algo type of resize algorithm (defualt `NEAREST`)
 * @return bool if operation sucssed or not.
 */
bool resize_warp(const cv::Mat& src, cv::Mat &dst, ResAlgo_type algo = ResAlgo_type::NEAREST);
