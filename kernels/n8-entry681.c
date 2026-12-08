#include <stddef.h>

/*
 * Based on froid's #606, froid-zen3-bf128-3row-es-n8-v6
 * https://autoprize.org/api/submission?id=606
 * B lookahead and coefficient scheduling reference: tcb_dna's #400
 * https://autoprize.org/api/submission?id=400
 */
static __attribute__((noinline, cold)) void
gemm_fallback(const float *restrict A, const float *restrict B,
              float *restrict C, int M, int N, int K)
{
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
                sum += A[(size_t)i * K + k] * B[(size_t)k * N + j];
            C[(size_t)i * N + j] = sum;
        }
}

__attribute__((hot, aligned(64)))
void challenge_gemm(const float *restrict A, const float *restrict B,
                    float *restrict C, int M, int N, int K)
{
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 8) | (N ^ 8) | (K ^ 8)) == 0, 1)) {
        const float *a = A + 32;
        const float *b = B + 32;
        float *c = C + 32;

        __asm__ __volatile__ (
            /* B rows 0 and 1 and A rows 0 through 2, depths 0 through 3. */
            "vmovups         -128(%[b]), %%ymm8\n\t"
            "vbroadcastf128  -128(%[a]), %%ymm10\n\t"
            "vbroadcastf128  -96(%[a]), %%ymm11\n\t"
            "vbroadcastf128  -64(%[a]), %%ymm12\n\t"
            "vmovups         -96(%[b]), %%ymm9\n\t"

            /* Depth 0. */
            "vpermilps       $0x00, %%ymm10, %%ymm13\n\t"
            "vpermilps       $0x00, %%ymm11, %%ymm14\n\t"
            "vpermilps       $0x00, %%ymm12, %%ymm15\n\t"
            "vmulps          %%ymm8, %%ymm13, %%ymm0\n\t"
            "vbroadcastss    -32(%[a]), %%ymm13\n\t"
            "vmulps          %%ymm8, %%ymm14, %%ymm1\n\t"
            "vbroadcastss    0(%[a]), %%ymm14\n\t"
            "vmulps          %%ymm8, %%ymm15, %%ymm2\n\t"
            "vbroadcastss    32(%[a]), %%ymm15\n\t"
            "vmulps          %%ymm8, %%ymm13, %%ymm3\n\t"
            "vbroadcastss    64(%[a]), %%ymm13\n\t"
            "vmulps          %%ymm8, %%ymm14, %%ymm4\n\t"
            "vbroadcastss    96(%[a]), %%ymm14\n\t"
            "vmulps          %%ymm8, %%ymm15, %%ymm5\n\t"
            "vmulps          %%ymm8, %%ymm13, %%ymm6\n\t"
            "vmulps          %%ymm8, %%ymm14, %%ymm7\n\t"

            /* Depth 1. */
            "vmovups         -64(%[b]), %%ymm8\n\t"
            "vpermilps       $0x55, %%ymm10, %%ymm13\n\t"
            "vpermilps       $0x55, %%ymm11, %%ymm14\n\t"
            "vpermilps       $0x55, %%ymm12, %%ymm15\n\t"
            "vfmadd231ps     %%ymm9, %%ymm13, %%ymm0\n\t"
            "vbroadcastss    -28(%[a]), %%ymm13\n\t"
            "vfmadd231ps     %%ymm9, %%ymm14, %%ymm1\n\t"
            "vbroadcastss    4(%[a]), %%ymm14\n\t"
            "vfmadd231ps     %%ymm9, %%ymm15, %%ymm2\n\t"
            "vbroadcastss    36(%[a]), %%ymm15\n\t"
            "vfmadd231ps     %%ymm9, %%ymm13, %%ymm3\n\t"
            "vbroadcastss    68(%[a]), %%ymm13\n\t"
            "vfmadd231ps     %%ymm9, %%ymm14, %%ymm4\n\t"
            "vbroadcastss    100(%[a]), %%ymm14\n\t"
            "vfmadd231ps     %%ymm9, %%ymm15, %%ymm5\n\t"
            "vfmadd231ps     %%ymm9, %%ymm13, %%ymm6\n\t"
            /* Row 6 has consumed its scalar. Load and extract the first A pair value. */
            "vbroadcastsd    -24(%[a]), %%ymm13\n\t"
            "vpermilps       $0x00, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps     %%ymm9, %%ymm14, %%ymm7\n\t"

            /* Depth 2. */
            "vmovups         -32(%[b]), %%ymm9\n\t"
            "vpermilps       $0xaa, %%ymm10, %%ymm14\n\t"
            "vfmadd231ps     %%ymm8, %%ymm15, %%ymm3\n\t"
            "vpermilps       $0xaa, %%ymm11, %%ymm15\n\t"
            "vfmadd231ps     %%ymm8, %%ymm14, %%ymm0\n\t"
            "vpermilps       $0xaa, %%ymm12, %%ymm14\n\t"
            "vfmadd231ps     %%ymm8, %%ymm15, %%ymm1\n\t"
            "vfmadd231ps     %%ymm8, %%ymm14, %%ymm2\n\t"
            "vbroadcastss    8(%[a]), %%ymm14\n\t"
            "vbroadcastss    40(%[a]), %%ymm15\n\t"
            "vfmadd231ps     %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps     %%ymm8, %%ymm15, %%ymm5\n\t"
            "vbroadcastss    72(%[a]), %%ymm14\n\t"
            "vbroadcastss    104(%[a]), %%ymm15\n\t"
            "vfmadd231ps     %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps     %%ymm8, %%ymm15, %%ymm7\n\t"

            /* Depth 3. The row 3 permute is the last read of packed ymm13. */
            "vmovups         0(%[b]), %%ymm8\n\t"
            "vpermilps       $0x55, %%ymm13, %%ymm15\n\t"
            "vpermilps       $0xff, %%ymm10, %%ymm14\n\t"
            /* The final pair permute writes ymm15. Reuse ymm13 for A[0,4] now. */
            "vbroadcastf128  -112(%[a]), %%ymm10\n\t"
            "vpermilps       $0x00, %%ymm10, %%ymm13\n\t"
            "vfmadd231ps     %%ymm9, %%ymm15, %%ymm3\n\t"
            "vpermilps       $0xff, %%ymm11, %%ymm15\n\t"
            "vbroadcastf128  -80(%[a]), %%ymm11\n\t"
            "vfmadd231ps     %%ymm9, %%ymm14, %%ymm0\n\t"
            "vpermilps       $0xff, %%ymm12, %%ymm14\n\t"
            "vbroadcastf128  -48(%[a]), %%ymm12\n\t"
            "vfmadd231ps     %%ymm9, %%ymm15, %%ymm1\n\t"
            "vfmadd231ps     %%ymm9, %%ymm14, %%ymm2\n\t"
            "vbroadcastss    12(%[a]), %%ymm14\n\t"
            "vbroadcastss    44(%[a]), %%ymm15\n\t"
            "vfmadd231ps     %%ymm9, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps     %%ymm9, %%ymm15, %%ymm5\n\t"
            "vbroadcastss    76(%[a]), %%ymm14\n\t"
            "vbroadcastss    108(%[a]), %%ymm15\n\t"
            "vfmadd231ps     %%ymm9, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps     %%ymm9, %%ymm15, %%ymm7\n\t"
            "vmovups         32(%[b]), %%ymm9\n\t"

            /* Depth 4 starts with its first coefficient and all three A quartets ready. */
            "vpermilps       $0x00, %%ymm11, %%ymm14\n\t"
            "vpermilps       $0x00, %%ymm12, %%ymm15\n\t"
            "vfmadd231ps     %%ymm8, %%ymm13, %%ymm0\n\t"
            "vbroadcastss    -16(%[a]), %%ymm13\n\t"
            "vfmadd231ps     %%ymm8, %%ymm14, %%ymm1\n\t"
            "vbroadcastss    16(%[a]), %%ymm14\n\t"
            "vfmadd231ps     %%ymm8, %%ymm15, %%ymm2\n\t"
            "vbroadcastss    48(%[a]), %%ymm15\n\t"
            "vfmadd231ps     %%ymm8, %%ymm13, %%ymm3\n\t"
            "vbroadcastss    80(%[a]), %%ymm13\n\t"
            "vfmadd231ps     %%ymm8, %%ymm14, %%ymm4\n\t"
            "vbroadcastss    112(%[a]), %%ymm14\n\t"
            "vfmadd231ps     %%ymm8, %%ymm15, %%ymm5\n\t"
            "vfmadd231ps     %%ymm8, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps     %%ymm8, %%ymm14, %%ymm7\n\t"
            "vmovups         64(%[b]), %%ymm8\n\t"

            /* Depth 5. */
            "vpermilps       $0x55, %%ymm10, %%ymm13\n\t"
            "vpermilps       $0x55, %%ymm11, %%ymm14\n\t"
            "vpermilps       $0x55, %%ymm12, %%ymm15\n\t"
            "vfmadd231ps     %%ymm9, %%ymm13, %%ymm0\n\t"
            "vbroadcastss    -12(%[a]), %%ymm13\n\t"
            "vfmadd231ps     %%ymm9, %%ymm14, %%ymm1\n\t"
            "vbroadcastss    20(%[a]), %%ymm14\n\t"
            "vfmadd231ps     %%ymm9, %%ymm15, %%ymm2\n\t"
            "vbroadcastss    52(%[a]), %%ymm15\n\t"
            "vfmadd231ps     %%ymm9, %%ymm13, %%ymm3\n\t"
            "vbroadcastss    84(%[a]), %%ymm13\n\t"
            "vfmadd231ps     %%ymm9, %%ymm14, %%ymm4\n\t"
            "vbroadcastss    116(%[a]), %%ymm14\n\t"
            "vfmadd231ps     %%ymm9, %%ymm15, %%ymm5\n\t"
            "vfmadd231ps     %%ymm9, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps     %%ymm9, %%ymm14, %%ymm7\n\t"
            "vmovups         96(%[b]), %%ymm9\n\t"

            /* Depth 6. */
            "vpermilps       $0xaa, %%ymm10, %%ymm13\n\t"
            "vpermilps       $0xaa, %%ymm11, %%ymm14\n\t"
            "vpermilps       $0xaa, %%ymm12, %%ymm15\n\t"
            "vfmadd231ps     %%ymm8, %%ymm13, %%ymm0\n\t"
            "vbroadcastss    -8(%[a]), %%ymm13\n\t"
            "vfmadd231ps     %%ymm8, %%ymm14, %%ymm1\n\t"
            "vbroadcastss    24(%[a]), %%ymm14\n\t"
            "vfmadd231ps     %%ymm8, %%ymm15, %%ymm2\n\t"
            "vbroadcastss    56(%[a]), %%ymm15\n\t"
            "vfmadd231ps     %%ymm8, %%ymm13, %%ymm3\n\t"
            "vbroadcastss    88(%[a]), %%ymm13\n\t"
            "vfmadd231ps     %%ymm8, %%ymm14, %%ymm4\n\t"
            "vbroadcastss    120(%[a]), %%ymm14\n\t"
            "vfmadd231ps     %%ymm8, %%ymm15, %%ymm5\n\t"
            "vfmadd231ps     %%ymm8, %%ymm13, %%ymm6\n\t"
            "vfmadd231ps     %%ymm8, %%ymm14, %%ymm7\n\t"

            /* Depth 7. */
            "vpermilps       $0xff, %%ymm10, %%ymm13\n\t"
            "vpermilps       $0xff, %%ymm11, %%ymm14\n\t"
            "vpermilps       $0xff, %%ymm12, %%ymm15\n\t"
            "vfmadd231ps     %%ymm9, %%ymm13, %%ymm0\n\t"
            "vbroadcastss    -4(%[a]), %%ymm13\n\t"
            "vfmadd231ps     %%ymm9, %%ymm14, %%ymm1\n\t"
            "vbroadcastss    28(%[a]), %%ymm14\n\t"
            "vfmadd231ps     %%ymm9, %%ymm15, %%ymm2\n\t"
            "vbroadcastss    60(%[a]), %%ymm15\n\t"
            "vfmadd231ps     %%ymm9, %%ymm13, %%ymm3\n\t"
            "vbroadcastss    92(%[a]), %%ymm13\n\t"
            "vfmadd231ps     %%ymm9, %%ymm14, %%ymm4\n\t"
            "vmovups         %%ymm0, -128(%[c])\n\t"
            "vbroadcastss    124(%[a]), %%ymm14\n\t"
            "vfmadd231ps     %%ymm9, %%ymm15, %%ymm5\n\t"
            "vmovups         %%ymm1, -96(%[c])\n\t"
            "vfmadd231ps     %%ymm9, %%ymm13, %%ymm6\n\t"
            "vmovups         %%ymm2, -64(%[c])\n\t"
            "vfmadd231ps     %%ymm9, %%ymm14, %%ymm7\n\t"
            "vmovups         %%ymm3, -32(%[c])\n\t"
            "vmovups         %%ymm4, 0(%[c])\n\t"
            "vmovups         %%ymm5, 32(%[c])\n\t"
            "vmovups         %%ymm6, 64(%[c])\n\t"
            "vmovups         %%ymm7, 96(%[c])\n\t"
            :
            : [a] "r"(a), [b] "r"(b), [c] "r"(c)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
              "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14",
              "ymm15", "memory"
        );
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
