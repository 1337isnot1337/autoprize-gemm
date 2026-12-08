/* Derived from rpinho #381, https://autoprize.org/api/submission?id=381 .
   The first output tile packs its live B vectors into the compact panel used for the remaining seven tiles. */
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

        #define FIRST32(k, b0, b1, bn0, bn1) \
            "vfmadd231ps " b0 ", %%ymm14, %%ymm6\n\t" \
            "vfmadd231ps " b1 ", %%ymm14, %%ymm7\n\t" \
            "vbroadcastss -128+(" #k ")*4(%[ap2]), %%ymm14\n\t" \
            "vmovups (" #k ")*128(%[bp]), " bn0 "\n\t" "vmovaps " bn0 ", (" #k "+1)*64(%[pk])\n\t" \
            "vmovups (" #k ")*128+32(%[bp]), " bn1 "\n\t" "vmovaps " bn1 ", (" #k "+1)*64+32(%[pk])\n\t" \
            "vfmadd231ps " b0 ", %%ymm15, %%ymm0\n\t" \
            "vfmadd231ps " b1 ", %%ymm15, %%ymm1\n\t" \
            "vbroadcastss    0+(" #k ")*4(%[ap]), %%ymm15\n\t" \
            "vfmadd231ps " b0 ", %%ymm14, %%ymm4\n\t" \
            "vfmadd231ps " b1 ", %%ymm14, %%ymm5\n\t" \
            "vbroadcastss    0+(" #k "+1)*4(%[ap2]), %%ymm14\n\t" \
            "vfmadd231ps " b0 ", %%ymm15, %%ymm2\n\t" \
            "vfmadd231ps " b1 ", %%ymm15, %%ymm3\n\t" \
            "vbroadcastss -128+(" #k "+1)*4(%[ap]), %%ymm15\n\t"

        #define FIRST32_PAIR(k) \
            FIRST32(k,   "%%ymm10", "%%ymm11", "%%ymm8",  "%%ymm9") \
            FIRST32(k+1, "%%ymm8",  "%%ymm9",  "%%ymm10", "%%ymm11")


static __attribute__((always_inline)) inline void first_rows(const float *a,const float *b,float *c,float *packed) {
    __asm__ volatile (
"vmovups -128(%[bp]), %%ymm8\n\t" "vmovaps %%ymm8, 0(%[pk])\n\t"
            "vmovups  -96(%[bp]), %%ymm9\n\t" "vmovaps %%ymm9, 32(%[pk])\n\t"
            "vbroadcastss    0(%[ap2]), %%ymm14\n\t"
            "vbroadcastss -128(%[ap]),  %%ymm15\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vmulps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -128(%[ap2]), %%ymm14\n\t"
            "vmovups    0(%[bp]), %%ymm10\n\t" "vmovaps %%ymm10, 64(%[pk])\n\t"
            "vmovups   32(%[bp]), %%ymm11\n\t" "vmovaps %%ymm11, 96(%[pk])\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vmulps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss    0(%[ap]),  %%ymm15\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vmulps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss    4(%[ap2]), %%ymm14\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vmulps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -124(%[ap]),  %%ymm15\n\t"

            FIRST32_PAIR(1)  FIRST32_PAIR(3)  FIRST32_PAIR(5)  FIRST32_PAIR(7)  FIRST32_PAIR(9)
            FIRST32_PAIR(11) FIRST32_PAIR(13) FIRST32_PAIR(15) FIRST32_PAIR(17) FIRST32_PAIR(19)
            FIRST32_PAIR(21) FIRST32_PAIR(23) FIRST32_PAIR(25) FIRST32_PAIR(27)
            FIRST32(29, "%%ymm10", "%%ymm11", "%%ymm8",  "%%ymm9")
            FIRST32(30, "%%ymm8",  "%%ymm9",  "%%ymm10", "%%ymm11")

            /* k = 31 */
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -128+124(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vbroadcastss    0+124(%[ap]),  %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"

            "vmovups %%ymm6, 384(%[cp])\n\t"
            "vmovups %%ymm7, 416(%[cp])\n\t"
            "vmovups %%ymm0,   0(%[cp])\n\t"
            "vmovups %%ymm1,  32(%[cp])\n\t"
            "vmovups %%ymm4, 256(%[cp])\n\t"
            "vmovups %%ymm5, 288(%[cp])\n\t"
            "vmovups %%ymm2, 128(%[cp])\n\t"
            "vmovups %%ymm3, 160(%[cp])\n\t"


      : : [ap] "r"(a+32),[ap2] "r"(a+96),[bp] "r"(b+32),[cp] "r"(c),[pk] "r"(packed)
      : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm14","ymm15","memory");
}
#undef FIRST32
#undef FIRST32_PAIR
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
            "vmovups (" #k ")*64(%[bp]), " bn0 "\n\t" \
            "vmovups (" #k ")*64+32(%[bp]), " bn1 "\n\t" \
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

        _Alignas(64) float packed[32*16];
        for(int col=0;col<32;col+=16) {
        first_rows(A,B+col,C+col,packed);
        const float *ap=A+4*32+32, *ap2=A+4*32+96, *bp=packed+16;
        float *cp=C+4*32+col; long icnt=7;
        __asm__ volatile (
            ".p2align 5\n\t"
            "0:\n\t"
            "vmovaps -64(%[bp]), %%ymm8\n\t"
            "vmovaps  -32(%[bp]), %%ymm9\n\t"
            "vbroadcastss    0(%[ap2]), %%ymm14\n\t"
            "vbroadcastss -128(%[ap]),  %%ymm15\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vmulps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -128(%[ap2]), %%ymm14\n\t"
            "vmovaps    0(%[bp]), %%ymm10\n\t"
            "vmovaps   32(%[bp]), %%ymm11\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vmulps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastss    0(%[ap]),  %%ymm15\n\t"
            "vmulps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vmulps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vbroadcastss    4(%[ap2]), %%ymm14\n\t"
            "vmulps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vmulps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -124(%[ap]),  %%ymm15\n\t"

            PP32_PAIR(1)  PP32_PAIR(3)  PP32_PAIR(5)  PP32_PAIR(7)  PP32_PAIR(9)
            PP32_PAIR(11) PP32_PAIR(13) PP32_PAIR(15) PP32_PAIR(17) PP32_PAIR(19)
            PP32_PAIR(21) PP32_PAIR(23) PP32_PAIR(25) PP32_PAIR(27)
            PP32(29, "%%ymm10", "%%ymm11", "%%ymm8",  "%%ymm9")
            PP32(30, "%%ymm8",  "%%ymm9",  "%%ymm10", "%%ymm11")

            /* k = 31 */
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -128+124(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vbroadcastss    0+124(%[ap]),  %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"

            "vmovups %%ymm6, 384(%[cp])\n\t"
            "vmovups %%ymm7, 416(%[cp])\n\t"
            "vmovups %%ymm0,   0(%[cp])\n\t"
            "vmovups %%ymm1,  32(%[cp])\n\t"
            "vmovups %%ymm4, 256(%[cp])\n\t"
            "vmovups %%ymm5, 288(%[cp])\n\t"
            "vmovups %%ymm2, 128(%[cp])\n\t"
            "vmovups %%ymm3, 160(%[cp])\n\t"

            "addq $512, %[ap]\n\t"
            "addq $512, %[ap2]\n\t"
            "addq $512, %[cp]\n\t"
            "decq %[icnt]\n\t"
            "jnz 0b\n\t"

            : [ap] "+&r"(ap),[ap2] "+&r"(ap2),[cp] "+&r"(cp),[icnt] "+&r"(icnt)
            : [bp] "r"(bp)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm14","ymm15","cc","memory"
        );
        }
        #undef PP32
        #undef PP32_PAIR
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
