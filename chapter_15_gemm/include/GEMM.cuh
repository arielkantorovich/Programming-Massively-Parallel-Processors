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
 * @brief [15.3 float4 store] like writeTile, but each row of the cell is stored in float4 chunks
 * (4 consecutive floats with one instruction). Falls back to scalar stores when a chunk crosses the
 * matrix edge or the address is not 16-byte aligned (N not a multiple of 4).
 * Requires n to be a multiple of 4.
 */
__device__ __forceinline__
void writeTileVec4(float* __restrict__ c, unsigned int ldc,
                   unsigned int maxRow, unsigned int maxCol,
                   float C_r[][tN], unsigned int m, unsigned int n)
{
    #pragma unroll
    for (unsigned int row = 0; row < m; row++)
    {
        if (row >= maxRow) continue;
        #pragma unroll
        for (unsigned int col = 0; col < n; col += 4)
        {
            float* p = &c[col + row * ldc];
            bool aligned = (reinterpret_cast<size_t>(p) % 16) == 0;
            if (aligned && col + 3 < maxCol)
                *reinterpret_cast<float4*>(p) =
                    make_float4(C_r[row][col], C_r[row][col + 1], C_r[row][col + 2], C_r[row][col + 3]);
            else
                for (unsigned int q = 0; q < 4; q++)
                    if (col + q < maxCol) p[q] = C_r[row][col + q];
        }
    }
}


/* ------------------------------------------------------------------------------------------------
 * [15.5] Coalesced storing of the output tile (Fig. 15.10)
 *
 * The thread still computes tM x tN outputs, but instead of one contiguous cell they are split into
 * 4x4 sub-tiles placed so that neighbouring lanes of a warp own neighbouring 4-column chunks of C.
 *
 *  step 1: the block tile (BM x BN) is divided into warp tiles of WM x WN.
 *  step 2: the 32 lanes of a warp form an 8 x 4 grid (laneRow = lane / 4, laneCol = lane % 4).
 *  step 3: the warp tile is divided into (tM/4) x (tN/4) quadrants of 32 x 16. In every quadrant each
 *          lane takes the 4x4 sub-tile at (laneRow * 4, laneCol * 4). Together these sub-tiles are the
 *          thread's logical tM x tN tile, stored in C_r[tM][tN] as before.
 *  step 4: mm loads the A and B strips from these positions (cellRow / cellCol), the FMA loop is unchanged.
 *  step 5: writeTile stores each sub-tile row with one float4. The 4 lanes of a lane-row write
 *          4 x 16 = 64 contiguous bytes, so one warp store instruction is fully coalesced.
 * ---------------------------------------------------------------------------------------------- */

// [15.5 step 1] warp tile: 8 lanes x tM rows, 4 lanes x tN columns
#define WM (8 * tM)
#define WN (4 * tN)
#define QUAD_M 32        // quadrant height: 8 lane-rows x 4 rows
#define QUAD_N 16        // quadrant width : 4 lane-cols x 4 columns

static_assert(tM % 4 == 0 && tN % 4 == 0, "15.5 layout: tM and tN must be multiples of 4");
static_assert(BM % WM == 0 && BN % WN == 0, "15.5 layout: BM must be a multiple of 8*tM and BN of 4*tN");
static_assert((BM / WM) * (BN / WN) * 32 == GEMM_THREADS, "15.5 layout: one warp per warp tile");

/**
 * @brief [15.5 step 3] row (inside the block tile) of register row i (0..tM-1) of this lane.
 * i / 4 selects the quadrant row, i % 4 the row inside the 4x4 sub-tile.
 */
__device__ __forceinline__
unsigned int cellRow(unsigned int i, unsigned int wRow, unsigned int laneRow)
{
    return wRow + (i / 4) * QUAD_M + laneRow * 4 + (i % 4);
}

/** @brief [15.5 step 3] column (inside the block tile) of register column j (0..tN-1) of this lane. */
__device__ __forceinline__
unsigned int cellCol(unsigned int j, unsigned int wCol, unsigned int laneCol)
{
    return wCol + (j / 4) * QUAD_N + laneCol * 4 + (j % 4);
}

/**
 * @brief [15.5 step 4] register-tiled multiply for the 15.5 layout: same as mm_register, but the A and
 * B strips are read from the rows / columns of the lane's 4x4 sub-tiles.
 * @param A_s shared A tile (BM x BK, row stride BK), B_s shared B tile (BK x BN, row stride BN)
 */
__device__ __forceinline__
void mm_register_coalesced(const float* __restrict__ A_s, const float* __restrict__ B_s,
                           unsigned int wRow, unsigned int wCol,
                           unsigned int laneRow, unsigned int laneCol, float C[][tN])
{
    #pragma unroll
    for (unsigned int k = 0; k < BK; k++)
    {
        float a_reg[tM];
        #pragma unroll
        for (unsigned int i = 0; i < tM; i++)
            a_reg[i] = A_s[cellRow(i, wRow, laneRow) * BK + k];

        float b_reg[tN];
        #pragma unroll
        for (unsigned int j = 0; j < tN; j++)
            b_reg[j] = B_s[k * BN + cellCol(j, wCol, laneCol)];

        #pragma unroll
        for (unsigned int i = 0; i < tM; i++)
            #pragma unroll
            for (unsigned int j = 0; j < tN; j++)
                C[i][j] += a_reg[i] * b_reg[j];
    }
}

/**
 * @brief [15.5 step 5] store the lane's sub-tiles with float4: one instruction per sub-tile row.
 * @param C global output matrix (M x N), (bRow, bCol) start of the block tile.
 * Falls back to scalar stores at the matrix edge or when N is not a multiple of 4.
 */
__device__ __forceinline__
void writeTileCoalesced(float* __restrict__ C, unsigned int M, unsigned int N,
                        unsigned int bRow, unsigned int bCol,
                        unsigned int wRow, unsigned int wCol,
                        unsigned int laneRow, unsigned int laneCol, float C_r[][tN])
{
    #pragma unroll
    for (unsigned int i = 0; i < tM; i++)
    {
        unsigned int row = bRow + cellRow(i, wRow, laneRow);
        if (row >= M) continue;
        #pragma unroll
        for (unsigned int j = 0; j < tN; j += 4)            // one 4x4 sub-tile row = one float4
        {
            unsigned int col = bCol + cellCol(j, wCol, laneCol);
            float* p = &C[(size_t)row * N + col];
            if (N % 4 == 0 && col + 3 < N)
                *reinterpret_cast<float4*>(p) =
                    make_float4(C_r[i][j], C_r[i][j + 1], C_r[i][j + 2], C_r[i][j + 3]);
            else
                for (unsigned int q = 0; q < 4; q++)
                    if (col + q < N) p[q] = C_r[i][j + q];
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

/**
 * @brief [15.5] same GEMM as mm_tiled_kernel, but with the coalesced thread-tile layout of Fig. 15.10.
 * Same launch configuration as mm_tiled_kernel.
 */
__global__
void mm_coalesced_kernel(const float* __restrict__ A, const float* __restrict__ B,
                         float* __restrict__ C, unsigned int M,
                         unsigned int N, unsigned int K);
