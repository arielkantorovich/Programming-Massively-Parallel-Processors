#pragma once
#include <cuda_runtime.h>

__global__
void naive_sum_resuction_kernel(float* __restrict__ input, float* __restrict__ output);

__global__ 
void reduce_div_reduction_sum(float* __restrict__ input, float* __restrict__ output);