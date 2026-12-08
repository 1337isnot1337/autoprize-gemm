/* Derived from rpinho, AutoPrize #449: https://autoprize.org/api/submission?id=449 .
 * Reserve the first pair of B vectors for this column panel. When a final-depth row reaches C, use its freed accumulator pair for the first products of the successor row tile. The final successor wraps to a valid input row. */
#include <stddef.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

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
        /* Ping-pong ymm14/15 with next-k A preload + disp8 A/B[0..1], full K=32 unrolled */
        #define PP32(k, b0, b1, bn0, bn1) \
            "vfmadd231ps " b0 ", %%ymm14, %%ymm6\n\t" \
            "vfmadd231ps " b1 ", %%ymm14, %%ymm7\n\t" \
            "vbroadcastss -128+(" #k ")*4(%[ap2]), %%ymm14\n\t" \
            "vmovups (" #k ")*128(%[bp]), " bn0 "\n\t" \
            "vmovups (" #k ")*128+32(%[bp]), " bn1 "\n\t" \
            "vfmadd231ps " b0 ", %%ymm15, %%ymm0\n\t" \
            "vfmadd231ps " b1 ", %%ymm15, %%ymm1\n\t" \
            "vbroadcastss    0+(" #k ")*4(%[ap]), %%ymm15\n\t" \
            "vfmadd231ps " b0 ", %%ymm14, %%ymm4\n\t" \
            "vfmadd231ps " b1 ", %%ymm14, %%ymm5\n\t" \
            "vbroadcastss    0+(" #k "+1)*4(%[ap2]), %%ymm14\n\t" \
            "vfmadd231ps " b0 ", %%ymm15, %%ymm2\n\t" \
            "vfmadd231ps " b1 ", %%ymm15, %%ymm3\n\t" \
            "vbroadcastss -128+(" #k "+1)*4(%[ap]), %%ymm15\n\t"

        #define PP32_PAIR(k) \
            PP32(k,   "%%ymm10", "%%ymm11", "%%ymm8",  "%%ymm9") \
            PP32(k+1, "%%ymm8",  "%%ymm9",  "%%ymm10", "%%ymm11")

        const float *ap  = A + 32;
        const float *ap2 = A + 96;
        const float *bp  = B + 32;
        float *cp        = C + 32;
        long jcnt = 2, icnt;
        const float *next;
        __asm__ __volatile__ (
            ".p2align 5\n\t"
            "2:\n\t"
            "movq $8, %[icnt]\n\t"
            "vmovups -128(%[bp]), %%ymm12\n\t"
            "vmovups -96(%[bp]), %%ymm13\n\t"
            "vbroadcastss 0(%[ap2]), %%ymm14\n\t"
            "vmulps %%ymm12, %%ymm14, %%ymm6\n\t"
            "vmulps %%ymm13, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -128(%[ap]), %%ymm15\n\t"
            "vmulps %%ymm12, %%ymm15, %%ymm0\n\t"
            "vmulps %%ymm13, %%ymm15, %%ymm1\n\t"
            ".p2align 5\n\t"
            "0:\n\t"
            "vbroadcastss -128(%[ap2]), %%ymm14\n\t"
            "vmovups 0(%[bp]), %%ymm10\n\t"
            "vmovups 32(%[bp]), %%ymm11\n\t"
            "vbroadcastss 0(%[ap]), %%ymm15\n\t"
            "vmulps %%ymm12, %%ymm14, %%ymm4\n\t"
            "vmulps %%ymm13, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 4(%[ap2]), %%ymm14\n\t"
            "vmulps %%ymm12, %%ymm15, %%ymm2\n\t"
            "vmulps %%ymm13, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -124(%[ap]), %%ymm15\n\t"
            PP32_PAIR(1)  PP32_PAIR(3)  PP32_PAIR(5)  PP32_PAIR(7)  PP32_PAIR(9)
            PP32_PAIR(11) PP32_PAIR(13) PP32_PAIR(15) PP32_PAIR(17) PP32_PAIR(19)
            PP32_PAIR(21) PP32_PAIR(23) PP32_PAIR(25) PP32_PAIR(27)
            PP32(29, "%%ymm10", "%%ymm11", "%%ymm8",  "%%ymm9")
            PP32(30, "%%ymm8",  "%%ymm9",  "%%ymm10", "%%ymm11")

            "leaq 384(%[ap]), %[next]\n\t"
            "cmpq $1, %[icnt]\n\t"
            "cmoveq %[first], %[next]\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -128+124(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vbroadcastss    0+124(%[ap]),  %%ymm15\n\t"
            "vmovups %%ymm6,  256(%[cp])\n\t"
            "vmovups %%ymm7,  288(%[cp])\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vbroadcastss 384(%[next]), %%ymm14\n\t"
            "vmulps %%ymm12, %%ymm14, %%ymm6\n\t"
            "vmulps %%ymm13, %%ymm14, %%ymm7\n\t"
            "vmovups %%ymm0, -128(%[cp])\n\t"
            "vmovups %%ymm1,  -96(%[cp])\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss 0(%[next]), %%ymm15\n\t"
            "vmulps %%ymm12, %%ymm15, %%ymm0\n\t"
            "vmulps %%ymm13, %%ymm15, %%ymm1\n\t"
            "vmovups %%ymm4,  128(%[cp])\n\t"
            "vmovups %%ymm5,  160(%[cp])\n\t"
            "vmovups %%ymm2,    0(%[cp])\n\t"
            "vmovups %%ymm3,   32(%[cp])\n\t"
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
            : [first] "r"(A)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
        #undef PP32
        #undef PP32_PAIR
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
