# Chapter 15: GEMM with a large tile

`C (M x N) = A (M x K) * B (K x N)`, row-major floats.

![GEMM tiling](images/gemm_tile_illustration.png)

## The idea

- Each block computes one **block tile** of C (`BM x BN`).
- Inside the block, each thread computes a small **thread cell** (`tM x tN`) and keeps it in **registers**.
- K is processed in phases of `BK`. In each phase:
  1. All threads load an A tile (`BM x BK`) and a B tile (`BK x BN`) into shared memory.
  2. Each thread multiplies its rows of the A tile by its columns of the B tile and accumulates into its registers.
- At the end, each thread writes its cell to C. Elements outside the matrix are zero-filled on load and skipped on write.

The kernel uses a 1D grid (one block per C tile) and a 1D block (one thread per cell):

![block and thread mapping](images/block_mapping.png)

## How to use it in code

```cpp
#include "gemm_wraps.cuh"

// h_A: M x K, h_B: K x N, h_C: M x N  (host arrays, row-major)
gemm(h_A, h_B, h_C, M, N, K);
```

`gemm` copies A and B to the GPU, runs the kernel, and copies the result back into `h_C`.

## Build

Run these in the `chapter_15_gemm` folder:

```
make
```

This creates the program `gemm`. To use other tile sizes, clean first and pass the values:

```
make clean
make BM=128 BN=128 BK=16 tM=8 tN=8
```

(`make` does not notice a changed tile value, so run `make clean` first.)

## Run

Without arguments, `./gemm` runs several examples and checks each one against a CPU result:

```
./gemm
```

```
tile BM=256 BN=64 BK=16, thread cell tM=8 tN=4, 512 threads per block
   64 x    64 x    64   max error 2.86e-06   OK
  100 x   130 x    70   max error 3.34e-06   OK
  256 x    64 x    16   max error 9.54e-07   OK
  257 x    65 x    17   max error 9.54e-07   OK
  500 x   600 x   700   max error 4.20e-05   OK
 1000 x     1 x   300   max error 1.14e-05   OK
    1 x  1000 x   300   max error 1.05e-05   OK
all OK
```

With three numbers, it runs one size (`M N K`):

```
./gemm 1024 1024 1024
```

The same with make:

```
make run M=1024 N=1024 K=1024
```

## Files

- `include/GEMM.cuh`, `src/GEMM.cu`: device functions (`clear`, `loadTile`, `mm`, `writeTile`) and `mm_tiled_kernel`.
- `include/gemm_wraps.cuh`, `src/gemm_wraps.cu`: the `gemm(h_A, h_B, h_C, M, N, K)` function.
- `src/main.cpp`: the examples and the CPU check.
- `Makefile`.
