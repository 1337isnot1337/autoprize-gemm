/*
 * Derived from runner2, AutoPrize #601, r2-n32-pp-disp8c-b0reg-v2:
 * https://autoprize.org/api/submission?id=601
 * Derived from rpinho, AutoPrize #449:
 * https://autoprize.org/api/submission?id=449
 * Successor multiply scheduling also follows 1337isnot1337, AutoPrize #512:
 * https://autoprize.org/api/submission?id=512
 */
#include <stddef.h>

static void gemm_fallback(const float *restrict A, const float *restrict B,
                          float *restrict C, int M, int N, int K)
{
    if (M <= 0 || N <= 0)
        return;
    for (int i = 0; i < M; ++i) {
        float *ci = C + (size_t)i * N;
        for (int j = 0; j < N; ++j)
            ci[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = A[(size_t)i * K + k];
            const float *bk = B + (size_t)k * N;
            for (int j = 0; j < N; ++j)
                ci[j] += a * bk[j];
        }
    }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
/*
 * Four rows by 16 columns. Register pairs 0/1, 2/3, 4/5, and 6/7
 * accumulate rows 0 through 3.
 * YMM12/13 and YMM10/11 keep the two depth-zero pairs resident.
 * The low B vector alternates between 8 and 14. Register 9
 * receives the high half after the last row frees it, and 15
 * broadcasts one A scalar at a time.
 */
#define DEPTH(K, L, LN) \
    "vbroadcastss (" #K ")*4(%[da2]), %%ymm15\n\t" \
    "vfmadd231ps " L ", %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss -128+(" #K ")*4(%[da]), %%ymm15\n\t" \
    "vfmadd231ps " L ", %%ymm15, %%ymm0\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t" \
    "vmovups (" #K ")*128(%[db]), " LN "\n\t" \
    "vbroadcastss -128+(" #K ")*4(%[da2]), %%ymm15\n\t" \
    "vfmadd231ps " L ", %%ymm15, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t" \
    "vbroadcastss 0+(" #K ")*4(%[da]), %%ymm15\n\t" \
    "vfmadd231ps " L ", %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t" \
    "vmovups (" #K ")*128+32(%[db]), %%ymm9\n\t"

void __attribute__((aligned(64)))
challenge_gemm(const float *restrict A, const float *restrict B,
               float *restrict C, int M, int N, int K)
{
    if (__builtin_expect(M != 32 || N != 32 || K != 32, 0)) {
        gemm_fallback(A, B, C, M, N, K);
        return;
    }
    const float *ap = A + 32, *ap2 = A + 96;
    const float *bp = B + 32, *right = B + 48;
    float *cp = C + 32, *cp2 = C + 96;
    const float *da, *da2, *db;
    int rows;
    __asm__ __volatile__(
        /* Load the depth-zero vectors and seed the first tile. */
        "vmovups -128(%[bp]), %%ymm12\n\t"
        "vmovups -96(%[bp]), %%ymm13\n\t"
        "vmovups -128(%[right]), %%ymm10\n\t"
        "vmovups -96(%[right]), %%ymm11\n\t"
        "2:\n\t"
        "movl $8, %k[rows]\n\t"
        "vbroadcastss 0(%[ap2]), %%ymm14\n\t"
        "vmulps %%ymm12, %%ymm14, %%ymm6\n\t"
        "vmulps %%ymm13, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -128(%[ap]), %%ymm15\n\t"
        "vmulps %%ymm12, %%ymm15, %%ymm0\n\t"
        "vmulps %%ymm13, %%ymm15, %%ymm1\n\t"
        ".p2align 5\n\t"
        "0:\n\t"
        "vmovups 0(%[bp]), %%ymm8\n\t"
        "vmovups 32(%[bp]), %%ymm9\n\t"
        "vbroadcastss -128(%[ap2]), %%ymm14\n\t"
        "vmulps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vmulps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 0(%[ap]), %%ymm15\n\t"
        "vmulps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vmulps %%ymm13, %%ymm15, %%ymm3\n\t"
        /* Rebase the depth cursors while keeping the column anchors. */
        "leaq 4(%[ap]), %[da]\n\t"
        "leaq 4(%[ap2]), %[da2]\n\t"
        "leaq 128(%[bp]), %[db]\n\t"
        /* Advance depths 1 through 30 and leave depth 31 live. */
        /* Repeat a 6-depth block 5 times. */
        "movl $5, %%ecx\n\t"
        ".p2align 4\n\t"
        "1:\n\t"
        DEPTH(0, "%%ymm8", "%%ymm14")
        DEPTH(1, "%%ymm14", "%%ymm8")
        DEPTH(2, "%%ymm8", "%%ymm14")
        DEPTH(3, "%%ymm14", "%%ymm8")
        DEPTH(4, "%%ymm8", "%%ymm14")
        DEPTH(5, "%%ymm14", "%%ymm8")
        /* Advance to the next depth block. */
        "addq $24, %[da]\n\t"
        "addq $24, %[da2]\n\t"
        "addq $768, %[db]\n\t"
        "decl %%ecx\n\t"
        "jnz 1b\n\t"
        /* Store the tile and slide 4 seeded accumulators into the next tile. */
        "vbroadcastss 124(%[ap2]), %%ymm14\n\t"
        "vbroadcastss -4(%[ap]), %%ymm15\n\t"
        "decl %k[rows]\n\t"
        "jz 3f\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -4(%[ap2]), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 124(%[ap]), %%ymm15\n\t"
        "vmovups %%ymm6, 0(%[cp2])\n\t"
        "vmovups %%ymm7, 32(%[cp2])\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 512(%[ap2]), %%ymm14\n\t"
        "vmulps %%ymm12, %%ymm14, %%ymm6\n\t"
        "vmulps %%ymm13, %%ymm14, %%ymm7\n\t"
        "vmovups %%ymm0, -128(%[cp])\n\t"
        "vmovups %%ymm1, -96(%[cp])\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 384(%[ap]), %%ymm15\n\t"
        "vmulps %%ymm12, %%ymm15, %%ymm0\n\t"
        "vmulps %%ymm13, %%ymm15, %%ymm1\n\t"
        "vmovups %%ymm4, -128(%[cp2])\n\t"
        "vmovups %%ymm5, -96(%[cp2])\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t"
        "vmovups %%ymm3, 32(%[cp])\n\t"
        "addq $512, %[ap]\n\t"
        "addq $512, %[ap2]\n\t"
        "addq $512, %[cp]\n\t"
        "addq $512, %[cp2]\n\t"
        "jmp 0b\n\t"
        /* Seed the first tile of the right panel using its resident B[0] pair. */
        "3:\n\t"
        "cmpq %[right], %[bp]\n\t"
        "je 4f\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -4(%[ap2]), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 124(%[ap]), %%ymm15\n\t"
        "vmovups %%ymm6, 0(%[cp2])\n\t"
        "vmovups %%ymm7, 32(%[cp2])\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss -3584(%[ap2]), %%ymm14\n\t"
        "vmulps %%ymm10, %%ymm14, %%ymm6\n\t"
        "vmulps %%ymm11, %%ymm14, %%ymm7\n\t"
        "vmovups %%ymm0, -128(%[cp])\n\t"
        "vmovups %%ymm1, -96(%[cp])\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -3712(%[ap]), %%ymm15\n\t"
        "vmulps %%ymm10, %%ymm15, %%ymm0\n\t"
        "vmulps %%ymm11, %%ymm15, %%ymm1\n\t"
        "vmovups %%ymm4, -128(%[cp2])\n\t"
        "vmovups %%ymm5, -96(%[cp2])\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t"
        "vmovups %%ymm3, 32(%[cp])\n\t"
        "movq %[right], %[bp]\n\t"
        "subq $3584, %[ap]\n\t"
        "subq $3584, %[ap2]\n\t"
        "subq $3520, %[cp]\n\t"
        "subq $3520, %[cp2]\n\t"
        "vmovaps %%ymm12, %%ymm8\n\t"
        "vmovaps %%ymm13, %%ymm9\n\t"
        "vmovaps %%ymm10, %%ymm12\n\t"
        "vmovaps %%ymm11, %%ymm13\n\t"
        "vmovaps %%ymm8, %%ymm10\n\t"
        "vmovaps %%ymm9, %%ymm11\n\t"
        "movl $8, %k[rows]\n\t"
        "jmp 0b\n\t"
        /* Drain the last tile without reading a successor. */
        "4:\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -4(%[ap2]), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 124(%[ap]), %%ymm15\n\t"
        "vmovups %%ymm6, 0(%[cp2])\n\t"
        "vmovups %%ymm7, 32(%[cp2])\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vmovups %%ymm0, -128(%[cp])\n\t"
        "vmovups %%ymm1, -96(%[cp])\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vmovups %%ymm4, -128(%[cp2])\n\t"
        "vmovups %%ymm5, -96(%[cp2])\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t"
        "vmovups %%ymm3, 32(%[cp])\n\t"
        "vzeroupper\n\t"
        : [ap] "+&r"(ap), [ap2] "+&r"(ap2), [bp] "+&r"(bp),
          [cp] "+&r"(cp), [cp2] "+&r"(cp2), [rows] "=&r"(rows),
          [da] "=&r"(da), [da2] "=&r"(da2), [db] "=&r"(db)
        : [right] "r"(right)
        : "rcx", "cc", "memory",
          "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
          "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
    );
}
#undef DEPTH
#else
void challenge_gemm(const float *restrict A, const float *restrict B,
                    float *restrict C, int M, int N, int K)
{
    gemm_fallback(A, B, C, M, N, K);
}
#endif
