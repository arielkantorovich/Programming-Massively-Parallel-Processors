#pragma once
#include <cuda_runtime.h>
#include <opencv2/core.hpp>
#include "cuda_utils.cuh"

struct PinnedImage
{
    cv::Mat mat; // view of painned memory

    PinnedImage(int rows, int cols, int type)
    {
        CUDA_CHECK(cudaMallocHost(&ptr, (size_t)rows * cols * CV_ELEM_SIZE(type)));
        mat = cv::Mat(rows, cols, type, ptr);
    }

    ~PinnedImage()  {pinned_release();}

    /** @brief release painned memory and cv view */
    void pinned_release()
    {
        if (ptr == nullptr) return;
        mat.release();
        CUDA_CHECK(cudaFreeHost(ptr));
        ptr = nullptr;
    }


    /** @name Non-copyable
    *  This object is the only owner of the pinned memory (a copy would free it twice). 
    * */
    PinnedImage(const PinnedImage&) = delete;       
    PinnedImage& operator=(const PinnedImage&) = delete;

    private:
        void* ptr = nullptr; 
};