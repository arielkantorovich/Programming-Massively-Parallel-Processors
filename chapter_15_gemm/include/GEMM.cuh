#pragma once
#include <cuda_runtime.h>

/** tile parameters, set from the Makefile (-DBM=... -DBN=... -DBK=... -DtM=... -DtN=...).
 *  Defaults were chosen by a sweep on an RTX 2050 (sm_86, 16 SMs): see README. */
#ifndef tN
#define tN 4
#endif

#ifndef tM
#define tM 8
#endif

#ifndef BM
#define BM 256
#endif

#ifndef BN
#define BN 64
#endif

#ifndef BK
#define BK 16
#endif
/********************************************* */

/** threads per block: one thread per (tM x tN) cell of the (BM x BN) block tile */
#define GEMM_THREADS ((BM / tM) * (BN / tN))

// The configuration must satisfy the loadTile requirements (1D block, see loadTile):
static_assert(BM % tM == 0 && BN % tN == 0, "BM must be a multiple of tM and BN a multiple of tN");
static_assert(GEMM_THREADS % 32 == 0 && GEMM_THREADS <= 1024, "threads per block must be a multiple of 32, at most 1024");
static_assert(GEMM_THREADS >= BK && GEMM_THREADS % BK == 0, "threads must be a multiple of BK (A tile load)");
static_assert(BM % (GEMM_THREADS / BK) == 0, "BM must be a multiple of threads / BK (A tile load)");
static_assert(GEMM_THREADS >= BN && GEMM_THREADS % BN == 0, "threads must be a multiple of BN (B tile load)");
static_assert(BK % (GEMM_THREADS / BN) == 0, "BK must be a multiple of threads / BN (B tile load)");
static_assert((BM * BK + BN * BK) * sizeof(float) <= 48 * 1024, "static shared memory limit is 48 KB");

/**
 * @brief Initialize the output tile array of `C_r` to zeros
 * @param m - number of rows in the thread cell (`tM`)
 * @param n - number of col in thread cell (`tN`)
 */
__device__ __forceinline__ 
void clear(float C_r[][tN], unsigned int m, unsigned int n)
{
    #pragma unroll
    for (unsigned int row=0; row < m; row++)
    {
        #pragma unroll
        for (unsigned int col=0; col < n; col++)
        {
            C_r[row][col] = 0.0f;
        }
    }
}

/**
 * @brief Load a tile from global memory into shared memory with all threads of the block.
 * Requires a 1D block (blockDim.x threads), blockDim.x a multiple of `width`,
 * blockDim.x >= width, and `height` a multiple of blockDim.x / width.
 * @param T starting address of the tile in global memory.
 * @param lda leading dimension (row stride) of the global matrix.
 * @param (maxRow, maxCol) Image boundary expressed in tile coordinates: how many rows and columns
 *        of the tile are still inside the image.
 *        e.g maxRow = M - tileStartRow, maxCol = K - tileStartCol
 * @param T_s starting address of the tile in shared memory.
 * @param lda_s leading dimension (row stride) in shared memory.
 * @param (height, width) full size of the tile (for example 64 x 16).
 * Elements outside the image are stored as 0.0f.
 */
__device__ __forceinline__ 
void loadTile(const float* __restrict__ T, unsigned int lda,
                              unsigned int maxRow, unsigned int maxCol,
                              float* __restrict__ T_s, unsigned int lda_s,
                              unsigned int height, unsigned int width)
{
    unsigned int rowsPerSubTile = blockDim.x / width;
    unsigned int numSubTiles = height / rowsPerSubTile;
    unsigned int col = threadIdx.x % width;
    #pragma unroll
    for (unsigned int subTile = 0; subTile < numSubTiles; subTile++)
    {
        unsigned int row = subTile * rowsPerSubTile + threadIdx.x / width;
        T_s[col + row * lda_s] = ((row < maxRow) && (col < maxCol)) ? T[col + row * lda] : 0.0f;
    }
}


/**
 * @brief matrix tile multiplication using thread level.
 * @param (m, n) dimension of thread level (`tMxtN` defualt)
 * @param k inner dim of thread level (`bK` defualt)
 * @param (a, b) starting adress of thread level input tiles.
 * @param (lda, ldb) leading dimension of the tile
 */
__device__ __forceinline__
void mm(unsigned int m, unsigned int n, unsigned int k,
        const float* __restrict__ a, unsigned int lda,
        const float* __restrict__ b, unsigned int ldb,
    float C[][tN])
    {
        #pragma unroll
        for (unsigned int row=0; row < m; row++)
        {
            #pragma unroll
            for (unsigned int col=0; col < n; col++)
            {
                #pragma unroll
                for (unsigned int i=0; i < k; i++)
                {
                    C[row][col] += a[i + row * lda] * b[col + i * ldb];
                }
            }
        }
    }


/**
 * @brief matrix tile multiplication using thread level with regesters
 * reduce shared memory access.
 * @param (m, n) dimension of thread level (`tMxtN` defualt)
 * @param k inner dim of thread level (`bK` defualt)
 * @param (a, b) starting adress of thread level input tiles.
 * @param (lda, ldb) leading dimension of the tile
 */
__device__ __forceinline__
void mm_register(unsigned int m, unsigned int n, unsigned int k,
        const float* __restrict__ a, unsigned int lda,
        const float* __restrict__ b, unsigned int ldb,
    float C[][tN])
    {
        #pragma unroll
        for (unsigned int i=0; i < k; i++)
        {
            // Load strip A to register
            float a_reg[tM];
            #pragma unroll
            for (unsigned int row=0; row < m; row++)
            {
                a_reg[row] = a[row*lda + i];
            }

            // load strip B to register
            float b_reg[tN];
            #pragma unroll
            for (unsigned int col=0; col < n; col++)
            {
                b_reg[col] = b[col + i*ldb];
            }

            // compute strip multiplication
            #pragma unroll
            for (unsigned int row=0; row < m; row++)
            {
                #pragma unroll
                for (unsigned int col=0; col < n; col++)
                {
                    C[row][col] += a_reg[row] * b_reg[col];
                }
            }
        }
    }

/**
 * @brief write tile results into the global memory from the registers
 * @param c address of the tile to be sotre in the global memory.
 * @param ldc leading dimension global mem (defualt `N`)
 * @param (maxRow, maxCol) Image boundary expressed in tile coordinates: how many rows and columns
 *        of the tile are still inside the image.
 *        e.g maxRow = M - tileStartRow, maxCol = K - tileStartCol
 * @param C[][tN] thread register data (defualt `tMxtN`)
 * @param (m, n) thread-level tile size (`tMxtN`)
 */
__device__ __forceinline__
void writeTile(float* __restrict__ c, unsigned int ldc,
                unsigned int maxRow, unsigned int maxCol,
                float C_r[][tN], unsigned int m, unsigned int n)
                {
                    #pragma unroll
                    for (unsigned int row=0; row < m; row++)
                    {
                        #pragma unroll
                        for (unsigned int col=0; col < n; col++)
                        {
                            if ((row < maxRow) && (col < maxCol))
                                c[col + row * ldc] = C_r[row][col];
                        }
                    }
                }

/**
 * @brief GEMM - general matrix multiplication using large tile technique C = A*B.
 * @param A input matrix size `MxK`.
 * @param B input matrix size `KxN`.
 * @param C output matrux size `MxN`. 
 * Launch: 1D grid of ceil(M/BM) * ceil(N/BN) blocks, 1D block of (BM/tM) * (BN/tN) threads.
 * Block b computes the C tile at tile-row b / ceil(N/BN) and tile-column b % ceil(N/BN).
 */
__global__
void mm_tiled_kernel(const float* __restrict__ A, const float* __restrict__ B,
                    float* __restrict__ C, unsigned int M,
                    unsigned int N, unsigned int K);
