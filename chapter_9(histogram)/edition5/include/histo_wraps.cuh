#pragma once
#include "histo_kernels.cuh"
#include <iostream>
#include <stdlib.h>
#include <stdio.h>
#include "cuda_utils.cuh"
#include <opencv2/opencv.hpp>


/**
 * @param h_hist caller-owned output array of NUM_BINS unsigned ints (optional, may be nullptr)
 * @return true on success
 */
bool launch_histo(const cv::Mat& h_img, unsigned int* h_hist = nullptr,
                  int THREADS_PER_BLOCK = 256, 
                  HistoAlgorithm algo_type = HistoAlgorithm::Naive,
                  bool debug = true,
                  int iters = 0);



bool CompareHist(const unsigned int* histCUDA, const float* histCV);