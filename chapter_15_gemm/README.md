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

## Register tiling

![register tiling](images/gemm_thread_tile_registers.png)

For each `k` of the shared tiles, a thread loads a strip of `tM` values of A and a strip of `tN` values of B into registers, then does all `tM x tN` multiply-adds from registers. Every A value is used `tN` times and every B value `tM` times, so shared memory is read `tM + tN` times instead of `2 * tM * tN`.

Code: `mm_register` in `include/GEMM.cuh:128`.

## Storing the output tile with float4 (15.3)

After the K loop each thread stores its cell. A scalar store writes one float per thread per instruction. A `float4` store writes 4 consecutive floats with one instruction, so the cell needs 4 times fewer store instructions.

Code: `writeTileVec4` in `include/GEMM.cuh:199`, used by `mm_tiled_kernel` in `src/GEMM.cu:47`. It falls back to scalar stores at the matrix edge and when N is not a multiple of 4 (a `float4` address must be 16-byte aligned). It needs `tN` to be a multiple of 4.

## Coalesced storing of the output tile (15.5)

With a contiguous cell, the threads of a warp own cells that are `tN` columns apart. With an 8 x 8 cell, even a `float4` store leaves gaps: lane 0 writes columns 0-3, lane 1 columns 8-11, so only half of every 32-byte memory sector is used. The fix is to keep the same `tM x tN` outputs per thread, but split them into **4 x 4 sub-tiles** placed so that neighbouring lanes own neighbouring columns.

![coalesced layout](images/coalesced_layout.png)

The kernel `mm_coalesced_kernel` (`src/GEMM.cu:52`) follows the figure. Each step is marked in the code with `[15.5 step N]`:

| Step | What | Code |
|---|---|---|
| 1 | The block tile is divided into warp tiles of `WM x WN = 8*tM x 4*tN` (64 x 32 for an 8 x 8 cell). Warp `w` gets `wRow = (w / (BN/WN)) * WM`, `wCol = (w % (BN/WN)) * WN`. | `include/GEMM.cuh:239`, `src/GEMM.cu:61` |
| 2 | The 32 lanes of a warp form an 8 x 4 grid: `laneRow = lane / 4`, `laneCol = lane % 4`. | `src/GEMM.cu:66` |
| 3 | The warp tile is divided into quadrants of 32 x 16. In every quadrant, a lane owns the 4 x 4 sub-tile at `(laneRow*4, laneCol*4)`. These sub-tiles together are the lane's logical `tM x tN` tile, kept in `C_r[tM][tN]` as before. `cellRow` / `cellCol` turn a register index into a position in the block tile. | `include/GEMM.cuh:254`, `include/GEMM.cuh:261`, `src/GEMM.cu:71` |
| 4 | `mm_register_coalesced` loads the A and B strips from those rows and columns. The multiply-add loop is the same as `mm_register`. | `include/GEMM.cuh:272`, `src/GEMM.cu:85` |
| 5 | `writeTileCoalesced` stores each row of each sub-tile with one `float4`. The 4 lanes of a lane-row write 4 x 4 = 16 contiguous floats (64 bytes), so every byte of every sector is used. | `include/GEMM.cuh:303`, `src/GEMM.cu:90` |

Loading the tiles (`loadTile`) does not change. `static_assert`s require `tM` and `tN` to be multiples of 4, `BM` a multiple of `8*tM` and `BN` a multiple of `4*tN`, with one warp per warp tile.

What one warp store instruction writes in one row of C:

![store pattern](images/store_pattern.png)

## How to use it in code

```cpp
#include "gemm_wraps.cuh"

// h_A: M x K, h_B: K x N, h_C: M x N  (host arrays, row-major)
gemm(h_A, h_B, h_C, M, N, K);                          // mm_tiled_kernel (default)
gemm(h_A, h_B, h_C, M, N, K, GemmKernel::Coalesced);   // mm_coalesced_kernel (15.5)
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
make BM=128 BN=128 BK=8 tM=8 tN=8
```

(`make` does not notice a changed tile value, so run `make clean` first.)

## Run

Without arguments, `./gemm` runs several examples with both kernels and checks each one against a CPU result:

```
./gemm
```

With three numbers, it checks one size (`M N K`):

```
./gemm 1024 1024 1024
```

Add `compare` to time both kernels on one size:

```
./gemm 2048 2048 2048 compare
```

```
 2048 x  2048 x  2048   tiled   10.686 ms ( 1607.7 GFLOP/s)   coalesced   11.583 ms ( 1483.2 GFLOP/s)
```

The same with make:

```
make run M=1024 N=1024 K=1024
```
