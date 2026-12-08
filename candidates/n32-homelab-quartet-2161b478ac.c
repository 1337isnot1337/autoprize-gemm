/* Cinna Davis #512 (https://autoprize.org/api/submission?id=512). For selected rows keep four adjacent A coefficients in each idle seed register. Refill the panel seed after the contiguous depth sweep. */
/* AutoPrize 32x32 FP32 GEMM.
 * Four-row FMA schedule from rpinho, #449.
 * https://autoprize.org/api/submission?id=449
 * Successor seeding from 1337isnot1337, #512.
 * https://autoprize.org/api/submission?id=512
 *
 * Visit the left panel in ascending row order and the right panel in
 * descending order. The turn retains the same four rows of A.
 */
#include <stddef.h>

static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    for (int i = 0; i < M; ++i) {
        float *ci = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) ci[j] = 0.0f;
        if (K <= 0) continue;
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
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 32) | (N ^ 32) | (K ^ 32)) == 0, 1)) {
        /* Interleave the FMAs for depth k with the loads for depth k + 1. */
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

        /* Depth 31 retires row 3, then row 0, then rows 2 and 1. */
        #define DRAIN_HIGH \
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t" \
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t" \
            "vbroadcastss -4(%[ap2]), %%ymm14\n\t" \
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t" \
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t" \
            "vbroadcastss 124(%[ap]), %%ymm15\n\t" \
            "vmovups %%ymm6, 256(%[cp])\n\t" \
            "vmovups %%ymm7, 288(%[cp])\n\t" \
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t" \
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        #define DRAIN_LOW \
            "vmovups %%ymm0, -128(%[cp])\n\t" \
            "vmovups %%ymm1, -96(%[cp])\n\t" \
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t" \
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        #define STORE_LAST \
            "vmovups %%ymm4, 128(%[cp])\n\t" \
            "vmovups %%ymm5, 160(%[cp])\n\t" \
            "vmovups %%ymm2, 0(%[cp])\n\t" \
            "vmovups %%ymm3, 32(%[cp])\n\t"

        /* A bases sit at local rows 1 and 3 for compact displacements.
         * The B base sits at depth 1 and the C base at local row 1. */
        const float *ap = A + 32;
        const float *ap2 = A + 96;
        const float *bp = B + 32;
        float *cp = C + 32;
        long step = 512;
        long tiles = 8, panels = 2;

        /* YMM12/13 carry the panel's depth-zero vector pair. YMM6/7 and
         * YMM0/1 enter the shared body with rows 3 and 0 already seeded. */
        __asm__ __volatile__ (
            "vmovups -128(%[bp]), %%ymm12\n\t"
            "vmovups -96(%[bp]), %%ymm13\n\t"
            "vbroadcastss 0(%[ap2]), %%ymm14\n\t"
            "vmulps %%ymm12, %%ymm14, %%ymm6\n\t"
            "vmulps %%ymm13, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -128(%[ap]), %%ymm15\n\t"
            "vmulps %%ymm12, %%ymm15, %%ymm0\n\t"
            "vmulps %%ymm13, %%ymm15, %%ymm1\n\t"
            "jmp 0f\n\t"
            "1:\n\t"
            /* YMM8/9 are free after depth 30. Load the two successor
             * scalars and seed their products as the old rows retire. */
            "vbroadcastss (%[ap2],%[step]), %%ymm8\n\t"
            "vbroadcastss -128(%[ap],%[step]), %%ymm9\n\t"
            DRAIN_HIGH
            "vmulps %%ymm12, %%ymm8, %%ymm6\n\t"
            "vmulps %%ymm13, %%ymm8, %%ymm7\n\t"
            DRAIN_LOW
            "vmulps %%ymm12, %%ymm9, %%ymm0\n\t"
            "vmulps %%ymm13, %%ymm9, %%ymm1\n\t"
            STORE_LAST
            "addq %[step], %[ap]\n\t"
            "addq %[step], %[ap2]\n\t"
            "addq %[step], %[cp]\n\t"
            ".p2align 5\n\t"
            "0:\n\t"
            /* Seed the remaining rows and enter the unrolled depth loop. */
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
            "vbroadcastf128 0(%[ap2]), %%ymm13\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -124(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vbroadcastf128 0(%[ap]), %%ymm12\n\t"
            "vpermilps $85, %%ymm12, %%ymm15\n\t"
            "vmovups 128(%[bp]), %%ymm8\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vpermilps $170, %%ymm13, %%ymm14\n\t"
            "vmovups 160(%[bp]), %%ymm9\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -120(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -120(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vpermilps $170, %%ymm12, %%ymm15\n\t"
            "vmovups 256(%[bp]), %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vpermilps $255, %%ymm13, %%ymm14\n\t"
            "vmovups 288(%[bp]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -116(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -116(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vpermilps $255, %%ymm12, %%ymm15\n\t"
            "vmovups 384(%[bp]), %%ymm8\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vbroadcastf128 16(%[ap2]), %%ymm13\n\t"
            "vpermilps $0, %%ymm13, %%ymm14\n\t"
            "vmovups 416(%[bp]), %%ymm9\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -112(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -112(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastf128 16(%[ap]), %%ymm12\n\t"
            "vpermilps $0, %%ymm12, %%ymm15\n\t"
            "vmovups 512(%[bp]), %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vpermilps $85, %%ymm13, %%ymm14\n\t"
            "vmovups 544(%[bp]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -108(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -108(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vpermilps $85, %%ymm12, %%ymm15\n\t"
            "vmovups 640(%[bp]), %%ymm8\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vpermilps $170, %%ymm13, %%ymm14\n\t"
            "vmovups 672(%[bp]), %%ymm9\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -104(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -104(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vpermilps $170, %%ymm12, %%ymm15\n\t"
            "vmovups 768(%[bp]), %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vpermilps $255, %%ymm13, %%ymm14\n\t"
            "vmovups 800(%[bp]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -100(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -100(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vpermilps $255, %%ymm12, %%ymm15\n\t"
            "vmovups 896(%[bp]), %%ymm8\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vbroadcastf128 32(%[ap2]), %%ymm13\n\t"
            "vpermilps $0, %%ymm13, %%ymm14\n\t"
            "vmovups 928(%[bp]), %%ymm9\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -96(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -96(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastf128 32(%[ap]), %%ymm12\n\t"
            "vpermilps $0, %%ymm12, %%ymm15\n\t"
            "vmovups 1024(%[bp]), %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vpermilps $85, %%ymm13, %%ymm14\n\t"
            "vmovups 1056(%[bp]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -92(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -92(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vpermilps $85, %%ymm12, %%ymm15\n\t"
            "vmovups 1152(%[bp]), %%ymm8\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vpermilps $170, %%ymm13, %%ymm14\n\t"
            "vmovups 1184(%[bp]), %%ymm9\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -88(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -88(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vpermilps $170, %%ymm12, %%ymm15\n\t"
            "vmovups 1280(%[bp]), %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vpermilps $255, %%ymm13, %%ymm14\n\t"
            "vmovups 1312(%[bp]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -84(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -84(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vpermilps $255, %%ymm12, %%ymm15\n\t"
            "vmovups 1408(%[bp]), %%ymm8\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vbroadcastf128 48(%[ap2]), %%ymm13\n\t"
            "vpermilps $0, %%ymm13, %%ymm14\n\t"
            "vmovups 1440(%[bp]), %%ymm9\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -80(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -80(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastf128 48(%[ap]), %%ymm12\n\t"
            "vpermilps $0, %%ymm12, %%ymm15\n\t"
            "vmovups 1536(%[bp]), %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vpermilps $85, %%ymm13, %%ymm14\n\t"
            "vmovups 1568(%[bp]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -76(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -76(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vpermilps $85, %%ymm12, %%ymm15\n\t"
            "vmovups 1664(%[bp]), %%ymm8\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vpermilps $170, %%ymm13, %%ymm14\n\t"
            "vmovups 1696(%[bp]), %%ymm9\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -72(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -72(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vpermilps $170, %%ymm12, %%ymm15\n\t"
            "vmovups 1792(%[bp]), %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vpermilps $255, %%ymm13, %%ymm14\n\t"
            "vmovups 1824(%[bp]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -68(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -68(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vpermilps $255, %%ymm12, %%ymm15\n\t"
            "vmovups 1920(%[bp]), %%ymm8\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vbroadcastf128 64(%[ap2]), %%ymm13\n\t"
            "vpermilps $0, %%ymm13, %%ymm14\n\t"
            "vmovups 1952(%[bp]), %%ymm9\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -64(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -64(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastf128 64(%[ap]), %%ymm12\n\t"
            "vpermilps $0, %%ymm12, %%ymm15\n\t"
            "vmovups 2048(%[bp]), %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vpermilps $85, %%ymm13, %%ymm14\n\t"
            "vmovups 2080(%[bp]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -60(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -60(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vpermilps $85, %%ymm12, %%ymm15\n\t"
            "vmovups 2176(%[bp]), %%ymm8\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vpermilps $170, %%ymm13, %%ymm14\n\t"
            "vmovups 2208(%[bp]), %%ymm9\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -56(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -56(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vpermilps $170, %%ymm12, %%ymm15\n\t"
            "vmovups 2304(%[bp]), %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vpermilps $255, %%ymm13, %%ymm14\n\t"
            "vmovups 2336(%[bp]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -52(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -52(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vpermilps $255, %%ymm12, %%ymm15\n\t"
            "vmovups 2432(%[bp]), %%ymm8\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vbroadcastf128 80(%[ap2]), %%ymm13\n\t"
            "vpermilps $0, %%ymm13, %%ymm14\n\t"
            "vmovups 2464(%[bp]), %%ymm9\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -48(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -48(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastf128 80(%[ap]), %%ymm12\n\t"
            "vpermilps $0, %%ymm12, %%ymm15\n\t"
            "vmovups 2560(%[bp]), %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vpermilps $85, %%ymm13, %%ymm14\n\t"
            "vmovups 2592(%[bp]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -44(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -44(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vpermilps $85, %%ymm12, %%ymm15\n\t"
            "vmovups 2688(%[bp]), %%ymm8\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vpermilps $170, %%ymm13, %%ymm14\n\t"
            "vmovups 2720(%[bp]), %%ymm9\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -40(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -40(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vpermilps $170, %%ymm12, %%ymm15\n\t"
            "vmovups 2816(%[bp]), %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vpermilps $255, %%ymm13, %%ymm14\n\t"
            "vmovups 2848(%[bp]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -36(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -36(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vpermilps $255, %%ymm12, %%ymm15\n\t"
            "vmovups 2944(%[bp]), %%ymm8\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vbroadcastf128 96(%[ap2]), %%ymm13\n\t"
            "vpermilps $0, %%ymm13, %%ymm14\n\t"
            "vmovups 2976(%[bp]), %%ymm9\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -32(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -32(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastf128 96(%[ap]), %%ymm12\n\t"
            "vpermilps $0, %%ymm12, %%ymm15\n\t"
            "vmovups 3072(%[bp]), %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vpermilps $85, %%ymm13, %%ymm14\n\t"
            "vmovups 3104(%[bp]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -28(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -28(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vpermilps $85, %%ymm12, %%ymm15\n\t"
            "vmovups 3200(%[bp]), %%ymm8\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vpermilps $170, %%ymm13, %%ymm14\n\t"
            "vmovups 3232(%[bp]), %%ymm9\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -24(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -24(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vpermilps $170, %%ymm12, %%ymm15\n\t"
            "vmovups 3328(%[bp]), %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vpermilps $255, %%ymm13, %%ymm14\n\t"
            "vmovups 3360(%[bp]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -20(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -20(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
            "vpermilps $255, %%ymm12, %%ymm15\n\t"
            "vmovups 3456(%[bp]), %%ymm8\n\t"
            "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
            "vbroadcastf128 112(%[ap2]), %%ymm13\n\t"
            "vpermilps $0, %%ymm13, %%ymm14\n\t"
            "vmovups 3488(%[bp]), %%ymm9\n\t"
            "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -16(%[ap]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
            "vbroadcastss -16(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
            "vbroadcastf128 112(%[ap]), %%ymm12\n\t"
            "vpermilps $0, %%ymm12, %%ymm15\n\t"
            "vmovups 3584(%[bp]), %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vpermilps $85, %%ymm13, %%ymm14\n\t"
            "vmovups 3616(%[bp]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -12(%[ap]), %%ymm15\n\t"
            "vmovups -128(%[bp]), %%ymm12\n\t"
            "vmovups -96(%[bp]), %%ymm13\n\t"
            PP32(29, "%%ymm10", "%%ymm11", "%%ymm8",  "%%ymm9")
            PP32(30, "%%ymm8",  "%%ymm9",  "%%ymm10", "%%ymm11")

            "decq %[tiles]\n\t"
            "jnz 1b\n\t"
            "decq %[panels]\n\t"
            "jz 2f\n\t"
            /* At the turn, load the right panel's depth-zero pair
             * before draining the left tile. The same A rows seed
             * YMM6/7 and YMM0/1 for the first right-panel tile. */
            "vmovups -64(%[bp]), %%ymm12\n\t"
            "vmovups -32(%[bp]), %%ymm13\n\t"
            "vbroadcastss 256(%[ap]), %%ymm8\n\t"
            "vbroadcastss -128(%[ap]), %%ymm9\n\t"
            DRAIN_HIGH
            "vmulps %%ymm12, %%ymm8, %%ymm6\n\t"
            "vmulps %%ymm13, %%ymm8, %%ymm7\n\t"
            DRAIN_LOW
            "vmulps %%ymm12, %%ymm9, %%ymm0\n\t"
            "vmulps %%ymm13, %%ymm9, %%ymm1\n\t"
            STORE_LAST
            "negq %[step]\n\t"
            "addq $64, %[cp]\n\t"
            "addq $64, %[bp]\n\t"
            "movq $8, %[tiles]\n\t"
            "jmp 0b\n\t"
            "2:\n\t"
            /* The final right-panel tile only completes and stores C. */
            DRAIN_HIGH
            DRAIN_LOW
            STORE_LAST
            : [ap] "+&r"(ap), [ap2] "+&r"(ap2), [bp] "+&r"(bp), [cp] "+&r"(cp),
              [tiles] "+&r"(tiles), [panels] "+&r"(panels), [step] "+&r"(step)
            :
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
        #undef STORE_LAST
        #undef DRAIN_LOW
        #undef DRAIN_HIGH
        #undef PP32
        #undef PP32_PAIR
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
