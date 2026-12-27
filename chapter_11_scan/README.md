# Chapter 11: Prefix sum (scan)

Inclusive scan: `y[i] = x[0] + x[1] + ... + x[i]`.

## Kogge-Stone scan (naive parallel scan)

![Kogge-Stone scan](aux/prefiex_scan_diagram.png)

Each thread owns one element in shared memory. In each step, every element adds the element `stride` positions to its left, and the stride doubles: 1, 2, 4, 8, ...

- After step 0 (stride 1), each element holds the sum of 2 elements: `x[i-1] + x[i]`.
- After step 1 (stride 2), 4 elements. After step k, `2^(k+1)` elements.
- After `log2(N)` steps, element `i` holds the sum of everything up to `i`.

In the figure (16 elements, 4 steps), the black boxes follow `y7` and `y15`: each step doubles how far back the sum reaches.

### The kernel (`src/prefix_scan.cu`)

```cpp
buff_s[threadIdx.x] = (idx < N) ? input[idx] : 0.0f;     // load, pad with 0
for (stride = 1; stride < blockDim.x; stride <<= 1)
{
    __syncthreads();                                      // previous step finished writing
    if (threadIdx.x >= stride) tmp = buff_s[t] + buff_s[t - stride];
    __syncthreads();                                      // everyone has read the old values
    if (threadIdx.x >= stride) buff_s[t] = tmp;
}
output[idx] = buff_s[threadIdx.x];
```

- **Two barriers per step.** A thread reads `buff_s[t - stride]`, which another thread updates in the same step. The value is first read into `tmp`, then all threads wait, then they write. Without the second barrier, a thread could read a value that was already updated in this step.
- **Threads with `threadIdx.x < stride`** already hold their final value, so they do nothing in that step.
- **Padding:** threads past `N` load `0.0f`, so they don't change the sums.
- **Work:** about `N * log2(N)` additions, against `N - 1` for a sequential scan. It is fast for one block because it has only `log2(N)` steps, but it is not work-efficient.

### Limits of this version

- **One block only:** `N` must be at most `SEGSIZE` (256 by default), and the kernel runs with `blockDim.x = SEGSIZE`, the size of the shared array.
- A scan of a large array needs the hierarchical scan: scan each block, scan the block totals, then add each block's offset to its elements.

## How to use it in code

```cpp
#include "prefix_scan_wraps.cuh"

// h_in, h_out: N floats on the host, N <= SEGSIZE
prefix_scan(h_in, h_out, N);
```

`prefix_scan` copies the input to the GPU, runs the kernel with one block, copies the result back, and returns `false` if `N` is out of range.

## Build

Run these in the `chapter_11_scan` folder:

```
make
```

This creates the program `scan`. To use another block size (at most 1024), clean first:

```
make clean
make SEGSIZE=1024
```

## Run

Without arguments, `./scan` runs several sizes, with all-ones input and with random integers, and compares each with a CPU scan:

```
./scan
```

```
Kogge-Stone inclusive scan, one block of SEGSIZE = 256 threads
N =    1  ones    last =       1  OK
N =    2  ones    last =       2  OK
N =   16  ones    last =      16  OK
N =  100  ones    last =     100  OK
N =  255  ones    last =     255  OK
N =  256  ones    last =     256  OK
N =    1  random  last =       3  OK
N =    2  random  last =      13  OK
N =   16  random  last =      66  OK
N =  100  random  last =     459  OK
N =  255  random  last =    1177  OK
N =  256  random  last =    1190  OK
all OK
```

With one number, it runs that size with random input:

```
./scan 200
```

The same with make:

```
make run N=200
```

A size larger than `SEGSIZE` is rejected:

```
prefix_scan: N must be in [1, 256] (single block), got 300
```

## Files

- `include/prefix_scan.cuh`, `src/prefix_scan.cu`: the `scan_prefiex_sum` kernel and `SEGSIZE`.
- `include/prefix_scan_wraps.cuh`, `src/prefix_scan_wraps.cu`: `prefix_scan(h_in, h_out, N)`.
- `include/cuda_utils.cuh`: `CUDA_CHECK`.
- `src/main.cpp`: the examples and the CPU check.
- `aux/prefiex_scan_diagram.png`: the Kogge-Stone figure.
- `Makefile`.
