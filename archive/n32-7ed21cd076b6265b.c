/* Adapted from kosters, AutoPrize entry #134: https://autoprize.org/api/submission?id=134
 * Pipeline the transition between 4x16 tiles: the last depth fills the next tile's B register bank and preloads its first two A coefficients through an in-bounds cyclic successor pointer.
 */
#include <stddef.h>
#include <immintrin.h>

static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        float *ci = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) ci[j] = 0.0f;
        const float *ai = A + (size_t)i * K;
        for (int k = 0; k < K; ++k) {
            float a = ai[k];
            const float *bk = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
        }
    }
}

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 32) | (N ^ 32) | (K ^ 32)) == 0, 1)) {
        /* 1-copy 4x16 double-buffered B, disp8 ap/ap2, FULL K=32 unrolled (0 k-branches!) */
        #define P4_32(k, b0, b1, bn0, bn1) \
            "vbroadcastss -128+(" #k ")*4(%[ap]), %%ymm12\n\t" \
            "vbroadcastss    0+(" #k ")*4(%[ap]), %%ymm13\n\t" \
            "vfmadd231ps " b0 ", %%ymm12, %%ymm0\n\t" \
            "vbroadcastss -128+(" #k ")*4(%[ap2]), %%ymm14\n\t" \
            "vfmadd231ps " b1 ", %%ymm12, %%ymm1\n\t" \
            "vbroadcastss    0+(" #k ")*4(%[ap2]), %%ymm15\n\t" \
            "vfmadd231ps " b0 ", %%ymm13, %%ymm2\n\t" \
            "vfmadd231ps " b1 ", %%ymm13, %%ymm3\n\t" \
            "vmovups (" #k "+1)*128(%[bp]), " bn0 "\n\t" \
            "vfmadd231ps " b0 ", %%ymm14, %%ymm4\n\t" \
            "vfmadd231ps " b1 ", %%ymm14, %%ymm5\n\t" \
            "vmovups (" #k "+1)*128+32(%[bp]), " bn1 "\n\t" \
            "vfmadd231ps " b0 ", %%ymm15, %%ymm6\n\t" \
            "vfmadd231ps " b1 ", %%ymm15, %%ymm7\n\t"

        #define P4_PAIR(k) \
            P4_32(k,   "%%ymm10", "%%ymm11", "%%ymm8",  "%%ymm9") \
            P4_32(k+1, "%%ymm8",  "%%ymm9",  "%%ymm10", "%%ymm11")

        const float *ap  = A + 32;
        const float *ap2 = A + 96;
        const float *bp  = B;
        float *cp        = C;
        long jcnt = 2, icnt;
        const float *next;
        __asm__ __volatile__ (
            ".p2align 5\n\t"
            "2:\n\t"
            "movq $8, %[icnt]\n\t"
            "vmovups   0(%[bp]), %%ymm8\n\t"
            "vmovups  32(%[bp]), %%ymm9\n\t"
            "vbroadcastss -128(%[ap]), %%ymm12\n\t"
            "vbroadcastss    0(%[ap]), %%ymm13\n\t"

            ".p2align 5\n\t"
            "0:\n\t"
            "vmulps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vbroadcastss -128(%[ap2]), %%ymm14\n\t"
            "vmulps %%ymm9, %%ymm12, %%ymm1\n\t"
            "vbroadcastss    0(%[ap2]), %%ymm15\n\t"
            "vmulps %%ymm8, %%ymm13, %%ymm2\n\t"
            "vmulps %%ymm9, %%ymm13, %%ymm3\n\t"
            "vmovups 128(%[bp]), %%ymm10\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vmulps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vmovups 160(%[bp]), %%ymm11\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm6\n\t"
            "vmulps %%ymm9, %%ymm15, %%ymm7\n\t"

            P4_PAIR(1)  P4_PAIR(3)  P4_PAIR(5)  P4_PAIR(7)  P4_PAIR(9)
            P4_PAIR(11) P4_PAIR(13) P4_PAIR(15) P4_PAIR(17) P4_PAIR(19)
            P4_PAIR(21) P4_PAIR(23) P4_PAIR(25) P4_PAIR(27)
            P4_32(29, "%%ymm10", "%%ymm11", "%%ymm8",  "%%ymm9")
            P4_32(30, "%%ymm8",  "%%ymm9",  "%%ymm10", "%%ymm11")

            "leaq 512(%[ap]), %[next]\n\t"
            "cmpq $1, %[icnt]\n\t"
            "cmoveq %[first], %[next]\n\t"
            "vbroadcastss -128+124(%[ap]), %%ymm12\n\t"
            "vbroadcastss    0+124(%[ap]), %%ymm13\n\t"
            "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"
            "vbroadcastss -128+124(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"
            "vmovups   0(%[bp]), %%ymm8\n\t"
            "vmovups  32(%[bp]), %%ymm9\n\t"
            "vbroadcastss    0+124(%[ap2]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"
            "vbroadcastss -128(%[next]), %%ymm12\n\t"
            "vbroadcastss    0(%[next]), %%ymm13\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"

            "vmovups %%ymm0,   0(%[cp])\n\t"
            "vmovups %%ymm1,  32(%[cp])\n\t"
            "vmovups %%ymm2, 128(%[cp])\n\t"
            "vmovups %%ymm3, 160(%[cp])\n\t"
            "vmovups %%ymm4, 256(%[cp])\n\t"
            "vmovups %%ymm5, 288(%[cp])\n\t"
            "vmovups %%ymm6, 384(%[cp])\n\t"
            "vmovups %%ymm7, 416(%[cp])\n\t"

            "addq $512, %[ap]\n\t"
            "addq $512, %[ap2]\n\t"
            "addq $512, %[cp]\n\t"
            "decq %[icnt]\n\t"
            "jnz 0b\n\t"

            "subq $4096, %[ap]\n\t"
            "subq $4096, %[ap2]\n\t"
            "subq $4032, %[cp]\n\t"
            "addq $64,   %[bp]\n\t"
            "decq %[jcnt]\n\t"
            "jnz 2b\n\t"
            : [ap] "+&r"(ap), [ap2] "+&r"(ap2), [bp] "+&r"(bp), [cp] "+&r"(cp),
              [jcnt] "+&r"(jcnt), [icnt] "=&r"(icnt), [next] "=&r"(next)
            : [first] "r"(A+32)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15",
              "cc","memory"
        );
        #undef P4_32
        #undef P4_PAIR
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
