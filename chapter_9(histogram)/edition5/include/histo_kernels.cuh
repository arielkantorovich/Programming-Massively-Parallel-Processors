#pragma once
#include <cuda_runtime.h>
#include <cuda/atomic>


#define NUM_BINS 256

enum class HistoAlgorithm {
    Naive,            // global atomics
    Privatized,       // shared-memory bins, merged to global
    Coarsened,        // several elements per thread
    Aggregated        // run-length aggregation before atomic
};

__global__
void naive_hist_kernel(const unsigned char* __restrict__ img, 
                       unsigned int* __restrict__ hist,
                        int size);


                        
__global__
void privat_hist_kernel(const unsigned char* __restrict__ img,
                                   unsigned int* __restrict__ hist,
                                   int size);