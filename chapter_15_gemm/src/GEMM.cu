#include "GEMM.cuh"

__global__
void mm_tiled_kernel(const float* __restrict__ A, const float* __restrict__ B,
                    float* __restrict__ C, unsigned int M,
                    unsigned int N, unsigned int K)
                    {
                        // define the starting of the block
                        // 1D grid: decode the tile row / tile column of this block (row-major over the C tiles)
                        unsigned int blocksPerRow = (N + BN - 1) / BN;
                        unsigned int bRow = (blockIdx.x / blocksPerRow) * BM;
                        unsigned int bCol = (blockIdx.x % blocksPerRow) * BN;

                        // Identify the thread - level inside the block
                        unsigned int tilesPerBlock = BN / tN;
                        unsigned int tx = threadIdx.x % tilesPerBlock;
                        unsigned int ty = threadIdx.x / tilesPerBlock;
                        unsigned int tRow = ty * tM;
                        unsigned int tCol = tx * tN;

                        // Initalize output tile in register
                        float C_r[tM][tN];
                        clear(C_r, tM, tN);

                        // shared memory tiles of A (BM x BK) and B (BK x BN)
                        __shared__ float A_s[BM * (BK+1)]; // the BK+1 is to prevent bank conflict
                        __shared__ float B_s[BN * BK];

                        // iterate over input tiles
                        #pragma unroll
                        for (unsigned int tile=0; tile < (K + BK - 1)/BK; tile++)
                        {
                            // Load A and B tiles to shared memory
                            loadTile(&A[tile * BK + bRow*K], K, M - bRow, K - tile * BK, &A_s[0], BK, BM, BK);
                            loadTile(&B[bCol + tile * BK* N], N, K - tile * BK, N - bCol, &B_s[0], BN, BK, BN);
                            __syncthreads();

                            // calculate tile matrix multiplication
                            mm_register(tM, tN, BK, &A_s[tRow*BK], BK, &B_s[tCol], BN, C_r);
                            __syncthreads();
                        }

                        // write output tile to global memory
                        float* c = &C[(bRow + tRow) * N + bCol + tCol];
                        unsigned int maxRow = (bRow + tRow < M) ? (M - (bRow + tRow)) : 0;
                        unsigned int maxCol = (bCol + tCol < N) ? (N - (bCol + tCol)) : 0;
                        writeTileVec4(c, N, maxRow, maxCol, C_r, tM, tN);   // [15.3 float4 store]
                    }


__global__
void mm_coalesced_kernel(const float* __restrict__ A, const float* __restrict__ B,
                         float* __restrict__ C, unsigned int M,
                         unsigned int N, unsigned int K)
{
    // block tile: same as mm_tiled_kernel
    unsigned int blocksPerRow = (N + BN - 1) / BN;
    unsigned int bRow = (blockIdx.x / blocksPerRow) * BM;
    unsigned int bCol = (blockIdx.x % blocksPerRow) * BN;

    // [15.5 step 1] which warp tile of the block tile this warp owns
    unsigned int warpId = threadIdx.x / 32;
    unsigned int wRow = (warpId / (BN / WN)) * WM;
    unsigned int wCol = (warpId % (BN / WN)) * WN;

    // [15.5 step 2] lane position in the 8 x 4 lane grid of the warp
    unsigned int lane = threadIdx.x % 32;
    unsigned int laneRow = lane / 4;
    unsigned int laneCol = lane % 4;

    // [15.5 step 3] the logical tM x tN tile (four 4x4 sub-tiles for 8x8), in registers
    float C_r[tM][tN];
    clear(C_r, tM, tN);

    __shared__ float A_s[BM * BK];
    __shared__ float B_s[BN * BK];

    for (unsigned int tile = 0; tile < (K + BK - 1) / BK; tile++)
    {
        // loading the tiles does not change
        loadTile(&A[tile * BK + bRow * K], K, M - bRow, K - tile * BK, &A_s[0], BK, BM, BK);
        loadTile(&B[bCol + tile * BK * N], N, K - tile * BK, N - bCol, &B_s[0], BN, BK, BN);
        __syncthreads();

        // [15.5 step 4] strips come from the rows/columns of the lane's sub-tiles
        mm_register_coalesced(A_s, B_s, wRow, wCol, laneRow, laneCol, C_r);
        __syncthreads();
    }

    // [15.5 step 5] coalesced float4 store of the sub-tiles
    writeTileCoalesced(C, M, N, bRow, bCol, wRow, wCol, laneRow, laneCol, C_r);
}
