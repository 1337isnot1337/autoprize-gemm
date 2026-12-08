/* 1337isnot1337. Choose an established matrix-product schedule for the host.
 * On AMD AVX-512, retain the seven independent products of our #384 in 28 vector
 * registers. On other AVX-512 CPUs, compute eight rows with two direct 16-column
 * vectors following the schedule derived from our #385 (itself based on rpinho #155).
 * The AVX2 path packs four shared transforms per operand in interleaved panels.
 * https://autoprize.org/api/submission?id=384
 * https://autoprize.org/api/submission?id=385
 * https://autoprize.org/api/submission?id=155 */
/* 1337isnot1337, derived from our winning 16x16 schedule, AutoPrize #289.
 * https://autoprize.org/api/submission?id=289
 * Encode A21 as A21+A22 and B12 as B12-B11 for a rank-seven block product.
 * Share P0+P3 between three quadrants, eliminating two cancelling adjustments as each 4x16 product is stored. */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((cold,noinline)) void rectangular(const float *a, const float *b, float *c,
                                                       int m, int n, int k) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float s = 0;
            for (int p = 0; p < k; ++p) s += a[(size_t)i*k+p] * b[(size_t)p*n+j];
            c[(size_t)i*n+j] = s;
        }
    }
}

#define DOT16(AS,AO,BS,BO) \
        "vmovups 0*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 0*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 0-128(%[a]), %%ymm14\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 0-128(%[a]), %%ymm15\n\t"\
        "vmulps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vmulps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 0-128(%[a]), %%ymm14\n\t"\
        "vmovups 1*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 1*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vmulps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vmulps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 0-128(%[a]), %%ymm15\n\t"\
        "vmulps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vmulps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 4-128(%[a]), %%ymm14\n\t"\
        "vmulps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vmulps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 4-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 4-128(%[a]), %%ymm14\n\t"\
        "vmovups 2*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 2*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 4-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 8-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 8-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 8-128(%[a]), %%ymm14\n\t"\
        "vmovups 3*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 3*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 8-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 12-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 12-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 12-128(%[a]), %%ymm14\n\t"\
        "vmovups 4*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 4*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 12-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 16-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 16-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 16-128(%[a]), %%ymm14\n\t"\
        "vmovups 5*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 5*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 16-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 20-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 20-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 20-128(%[a]), %%ymm14\n\t"\
        "vmovups 6*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 6*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 20-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 24-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 24-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 24-128(%[a]), %%ymm14\n\t"\
        "vmovups 7*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 7*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 24-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 28-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 28-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 28-128(%[a]), %%ymm14\n\t"\
        "vmovups 8*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 8*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 28-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 32-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 32-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 32-128(%[a]), %%ymm14\n\t"\
        "vmovups 9*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 9*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 32-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 36-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 36-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 36-128(%[a]), %%ymm14\n\t"\
        "vmovups 10*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 10*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 36-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 40-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 40-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 40-128(%[a]), %%ymm14\n\t"\
        "vmovups 11*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 11*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 40-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 44-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 44-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 44-128(%[a]), %%ymm14\n\t"\
        "vmovups 12*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 12*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 44-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 48-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 48-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 48-128(%[a]), %%ymm14\n\t"\
        "vmovups 13*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 13*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 48-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 52-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 52-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 52-128(%[a]), %%ymm14\n\t"\
        "vmovups 14*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 14*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 52-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 56-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 56-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 56-128(%[a]), %%ymm14\n\t"\
        "vmovups 15*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 15*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 56-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4*" #AO " + 60-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4*" #AO " + 60-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4*" #AO " + 60-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4*" #AO " + 60-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"

static void __attribute__((aligned(64))) packed_seven(const float *restrict a,const float *restrict b,float *restrict c,int m,int n,int k) {
    if(__builtin_expect((m^32)|(n^32)|(k^32),0)){rectangular(a,b,c,m,n,k);return;}
    _Alignas(64) float x[256], y[1024];
        for(int r=0;r<16;++r) for(int j=0;j<16;j+=8) {
            const float *src=b+r*32+j;
            __m256 a0=_mm256_loadu_ps(src),a1=_mm256_loadu_ps(src+16);
            __m256 a2=_mm256_loadu_ps(src+512),a3=_mm256_loadu_ps(src+528);
            __m256 t0=_mm256_sub_ps(a1,a0);
            __asm__("" : "+x"(t0));
            __m256 t1=_mm256_sub_ps(a3,t0);
            __asm__("" : "+x"(t1));
            __m256 t2=_mm256_sub_ps(a3,a1),t3=_mm256_sub_ps(t1,a2);
            _mm256_store_ps(y+0+r*64+j,t0);
            _mm256_store_ps(y+16+r*64+j,t1);
            _mm256_store_ps(y+32+r*64+j,t2);
            _mm256_store_ps(y+48+r*64+j,t3);
        }
    for(int i=0;i<16;i+=4){
        for(int r=0;r<4;++r) for(int j=0;j<16;j+=8) {
            const float *src=a+(i+r)*32+j;
            __m256 a0=_mm256_loadu_ps(src),a1=_mm256_loadu_ps(src+16);
            __m256 a2=_mm256_loadu_ps(src+512),a3=_mm256_loadu_ps(src+528);
            __m256 t0=_mm256_add_ps(a2,a3);
            __asm__("" : "+x"(t0));
            __m256 t1=_mm256_sub_ps(t0,a0);
            __asm__("" : "+x"(t1));
            __m256 t2=_mm256_sub_ps(a0,a2),t3=_mm256_sub_ps(a1,t1);
            _mm256_store_ps(x+0+r*64+j,t0);
            _mm256_store_ps(x+16+r*64+j,t1);
            _mm256_store_ps(x+32+r*64+j,t2);
            _mm256_store_ps(x+48+r*64+j,t3);
        }
        __asm__ volatile(
            DOT16(32,0,32,0)
            "vmovups %%ymm6, 256(%[c])\n\t"
            "vmovups %%ymm7, 288(%[c])\n\t"
            "vmovups %%ymm0, -128(%[c])\n\t"
            "vmovups %%ymm1, -96(%[c])\n\t"
            "vmovups %%ymm4, 128(%[c])\n\t"
            "vmovups %%ymm5, 160(%[c])\n\t"
            "vmovups %%ymm2, 0(%[c])\n\t"
            "vmovups %%ymm3, 32(%[c])\n\t"
            : : [a] "r"((size_t)(a+i*32)+128), [b] "r"((size_t)(b)+128), [c] "r"((size_t)(c+i*32)+128)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
        __asm__ volatile(
            DOT16(64,16,64,16)
            "vaddps 256(%[c]), %%ymm6, %%ymm8\n\t"
            "vmovups %%ymm8, 2368(%[c])\n\t"
            "vaddps 288(%[c]), %%ymm7, %%ymm8\n\t"
            "vmovups %%ymm8, 2400(%[c])\n\t"
            "vaddps -128(%[c]), %%ymm0, %%ymm8\n\t"
            "vmovups %%ymm8, 1984(%[c])\n\t"
            "vaddps -96(%[c]), %%ymm1, %%ymm8\n\t"
            "vmovups %%ymm8, 2016(%[c])\n\t"
            "vaddps 128(%[c]), %%ymm4, %%ymm8\n\t"
            "vmovups %%ymm8, 2240(%[c])\n\t"
            "vaddps 160(%[c]), %%ymm5, %%ymm8\n\t"
            "vmovups %%ymm8, 2272(%[c])\n\t"
            "vaddps 0(%[c]), %%ymm2, %%ymm8\n\t"
            "vmovups %%ymm8, 2112(%[c])\n\t"
            "vaddps 32(%[c]), %%ymm3, %%ymm8\n\t"
            "vmovups %%ymm8, 2144(%[c])\n\t"
            : : [a] "r"((size_t)(x)+128), [b] "r"((size_t)(y)+128), [c] "r"((size_t)(c+i*32)+128)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
        __asm__ volatile(
            DOT16(32,0,32,512)
            "vaddps 256(%[c]), %%ymm6, %%ymm8\n\t"
            "vmovups %%ymm8, 256(%[c])\n\t"
            "vaddps 288(%[c]), %%ymm7, %%ymm8\n\t"
            "vmovups %%ymm8, 288(%[c])\n\t"
            "vaddps -128(%[c]), %%ymm0, %%ymm8\n\t"
            "vmovups %%ymm8, -128(%[c])\n\t"
            "vaddps -96(%[c]), %%ymm1, %%ymm8\n\t"
            "vmovups %%ymm8, -96(%[c])\n\t"
            "vaddps 128(%[c]), %%ymm4, %%ymm8\n\t"
            "vmovups %%ymm8, 128(%[c])\n\t"
            "vaddps 160(%[c]), %%ymm5, %%ymm8\n\t"
            "vmovups %%ymm8, 160(%[c])\n\t"
            "vaddps 0(%[c]), %%ymm2, %%ymm8\n\t"
            "vmovups %%ymm8, 0(%[c])\n\t"
            "vaddps 32(%[c]), %%ymm3, %%ymm8\n\t"
            "vmovups %%ymm8, 32(%[c])\n\t"
            : : [a] "r"((size_t)(a+i*32+16)+128), [b] "r"((size_t)(b)+128), [c] "r"((size_t)(c+i*32)+128)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
        __asm__ volatile(
            DOT16(64,0,64,0)
            "vaddps 2368(%[c]), %%ymm6, %%ymm8\n\t"
            "vmovups %%ymm8, 320(%[c])\n\t"
            "vaddps 2400(%[c]), %%ymm7, %%ymm8\n\t"
            "vmovups %%ymm8, 352(%[c])\n\t"
            "vaddps 1984(%[c]), %%ymm0, %%ymm8\n\t"
            "vmovups %%ymm8, -64(%[c])\n\t"
            "vaddps 2016(%[c]), %%ymm1, %%ymm8\n\t"
            "vmovups %%ymm8, -32(%[c])\n\t"
            "vaddps 2240(%[c]), %%ymm4, %%ymm8\n\t"
            "vmovups %%ymm8, 192(%[c])\n\t"
            "vaddps 2272(%[c]), %%ymm5, %%ymm8\n\t"
            "vmovups %%ymm8, 224(%[c])\n\t"
            "vaddps 2112(%[c]), %%ymm2, %%ymm8\n\t"
            "vmovups %%ymm8, 64(%[c])\n\t"
            "vaddps 2144(%[c]), %%ymm3, %%ymm8\n\t"
            "vmovups %%ymm8, 96(%[c])\n\t"
            : : [a] "r"((size_t)(x)+128), [b] "r"((size_t)(y)+128), [c] "r"((size_t)(c+i*32)+128)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
        __asm__ volatile(
            DOT16(64,32,64,32)
            "vaddps 2368(%[c]), %%ymm6, %%ymm8\n\t"
            "vaddps 320(%[c]), %%ymm6, %%ymm9\n\t"
            "vmovups %%ymm8, 2304(%[c])\n\t"
            "vmovups %%ymm9, 2368(%[c])\n\t"
            "vaddps 2400(%[c]), %%ymm7, %%ymm8\n\t"
            "vaddps 352(%[c]), %%ymm7, %%ymm9\n\t"
            "vmovups %%ymm8, 2336(%[c])\n\t"
            "vmovups %%ymm9, 2400(%[c])\n\t"
            "vaddps 1984(%[c]), %%ymm0, %%ymm8\n\t"
            "vaddps -64(%[c]), %%ymm0, %%ymm9\n\t"
            "vmovups %%ymm8, 1920(%[c])\n\t"
            "vmovups %%ymm9, 1984(%[c])\n\t"
            "vaddps 2016(%[c]), %%ymm1, %%ymm8\n\t"
            "vaddps -32(%[c]), %%ymm1, %%ymm9\n\t"
            "vmovups %%ymm8, 1952(%[c])\n\t"
            "vmovups %%ymm9, 2016(%[c])\n\t"
            "vaddps 2240(%[c]), %%ymm4, %%ymm8\n\t"
            "vaddps 192(%[c]), %%ymm4, %%ymm9\n\t"
            "vmovups %%ymm8, 2176(%[c])\n\t"
            "vmovups %%ymm9, 2240(%[c])\n\t"
            "vaddps 2272(%[c]), %%ymm5, %%ymm8\n\t"
            "vaddps 224(%[c]), %%ymm5, %%ymm9\n\t"
            "vmovups %%ymm8, 2208(%[c])\n\t"
            "vmovups %%ymm9, 2272(%[c])\n\t"
            "vaddps 2112(%[c]), %%ymm2, %%ymm8\n\t"
            "vaddps 64(%[c]), %%ymm2, %%ymm9\n\t"
            "vmovups %%ymm8, 2048(%[c])\n\t"
            "vmovups %%ymm9, 2112(%[c])\n\t"
            "vaddps 2144(%[c]), %%ymm3, %%ymm8\n\t"
            "vaddps 96(%[c]), %%ymm3, %%ymm9\n\t"
            "vmovups %%ymm8, 2080(%[c])\n\t"
            "vmovups %%ymm9, 2144(%[c])\n\t"
            : : [a] "r"((size_t)(x)+128), [b] "r"((size_t)(y)+128), [c] "r"((size_t)(c+i*32)+128)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
        __asm__ volatile(
            DOT16(64,48,32,528)
            "vaddps 320(%[c]), %%ymm6, %%ymm8\n\t"
            "vmovups %%ymm8, 320(%[c])\n\t"
            "vaddps 352(%[c]), %%ymm7, %%ymm8\n\t"
            "vmovups %%ymm8, 352(%[c])\n\t"
            "vaddps -64(%[c]), %%ymm0, %%ymm8\n\t"
            "vmovups %%ymm8, -64(%[c])\n\t"
            "vaddps -32(%[c]), %%ymm1, %%ymm8\n\t"
            "vmovups %%ymm8, -32(%[c])\n\t"
            "vaddps 192(%[c]), %%ymm4, %%ymm8\n\t"
            "vmovups %%ymm8, 192(%[c])\n\t"
            "vaddps 224(%[c]), %%ymm5, %%ymm8\n\t"
            "vmovups %%ymm8, 224(%[c])\n\t"
            "vaddps 64(%[c]), %%ymm2, %%ymm8\n\t"
            "vmovups %%ymm8, 64(%[c])\n\t"
            "vaddps 96(%[c]), %%ymm3, %%ymm8\n\t"
            "vmovups %%ymm8, 96(%[c])\n\t"
            : : [a] "r"((size_t)(x)+128), [b] "r"((size_t)(b)+128), [c] "r"((size_t)(c+i*32)+128)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
        __asm__ volatile(
            DOT16(32,0,64,48)
            "vmovups 2304(%[c]), %%ymm8\n\t"
            "vsubps %%ymm6, %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, 2304(%[c])\n\t"
            "vmovups 2336(%[c]), %%ymm8\n\t"
            "vsubps %%ymm7, %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, 2336(%[c])\n\t"
            "vmovups 1920(%[c]), %%ymm8\n\t"
            "vsubps %%ymm0, %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, 1920(%[c])\n\t"
            "vmovups 1952(%[c]), %%ymm8\n\t"
            "vsubps %%ymm1, %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, 1952(%[c])\n\t"
            "vmovups 2176(%[c]), %%ymm8\n\t"
            "vsubps %%ymm4, %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, 2176(%[c])\n\t"
            "vmovups 2208(%[c]), %%ymm8\n\t"
            "vsubps %%ymm5, %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, 2208(%[c])\n\t"
            "vmovups 2048(%[c]), %%ymm8\n\t"
            "vsubps %%ymm2, %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, 2048(%[c])\n\t"
            "vmovups 2080(%[c]), %%ymm8\n\t"
            "vsubps %%ymm3, %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, 2080(%[c])\n\t"
            : : [a] "r"((size_t)(a+i*32+528)+128), [b] "r"((size_t)(y)+128), [c] "r"((size_t)(c+i*32)+128)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
    }
}

#undef DOT16

#define DOT7_SEED(K) \
            "vmovups 0+128*" #K "(%[b]), %%zmm28\n\t"\
            "vmovups 64+128*" #K "(%[b]), %%zmm29\n\t"\
            "vmovups 2048+128*" #K "(%[b]), %%zmm30\n\t"\
            "vmovups 2112+128*" #K "(%[b]), %%zmm31\n\t"\
            "vmulps 0+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm0\n\t"\
            "vmulps 128+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm1\n\t"\
            "vmulps 256+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm2\n\t"\
            "vmulps 384+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm3\n\t"\
            "vmulps 64+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm4\n\t"\
            "vmulps 192+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm5\n\t"\
            "vmulps 320+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm6\n\t"\
            "vmulps 448+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm7\n\t"\
            "vmulps 768+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm20\n\t"\
            "vmulps 832+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm21\n\t"\
            "vmulps 896+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm22\n\t"\
            "vmulps 960+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm23\n\t"\
            "vsubps %%zmm28, %%zmm29, %%zmm28\n\t"\
            "vsubps %%zmm29, %%zmm31, %%zmm29\n\t"\
            "vmulps 0+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm8\n\t"\
            "vmulps 64+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm9\n\t"\
            "vmulps 128+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm10\n\t"\
            "vmulps 192+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm11\n\t"\
            "vmulps 512+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm16\n\t"\
            "vmulps 576+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm17\n\t"\
            "vmulps 640+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm18\n\t"\
            "vmulps 704+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm19\n\t"\
            "vsubps %%zmm28, %%zmm31, %%zmm28\n\t"\
            "vmulps 256+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm12\n\t"\
            "vmulps 320+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm13\n\t"\
            "vmulps 384+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm14\n\t"\
            "vmulps 448+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm15\n\t"\
            "vsubps %%zmm30, %%zmm28, %%zmm28\n\t"\
            "vmulps 2112+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm24\n\t"\
            "vmulps 2240+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm25\n\t"\
            "vmulps 2368+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm26\n\t"\
            "vmulps 2496+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm27\n\t"
#define DOT7_FMA(K) \
            "vmovups 0+128*" #K "(%[b]), %%zmm28\n\t"\
            "vmovups 64+128*" #K "(%[b]), %%zmm29\n\t"\
            "vmovups 2048+128*" #K "(%[b]), %%zmm30\n\t"\
            "vmovups 2112+128*" #K "(%[b]), %%zmm31\n\t"\
            "vfmadd231ps 0+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm0\n\t"\
            "vfmadd231ps 128+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm1\n\t"\
            "vfmadd231ps 256+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm2\n\t"\
            "vfmadd231ps 384+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm3\n\t"\
            "vfmadd231ps 64+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm4\n\t"\
            "vfmadd231ps 192+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm5\n\t"\
            "vfmadd231ps 320+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm6\n\t"\
            "vfmadd231ps 448+4*" #K "(%[a])%{1to16%}, %%zmm30, %%zmm7\n\t"\
            "vfmadd231ps 768+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm20\n\t"\
            "vfmadd231ps 832+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm21\n\t"\
            "vfmadd231ps 896+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm22\n\t"\
            "vfmadd231ps 960+4*" #K "(%[x])%{1to16%}, %%zmm31, %%zmm23\n\t"\
            "vsubps %%zmm28, %%zmm29, %%zmm28\n\t"\
            "vsubps %%zmm29, %%zmm31, %%zmm29\n\t"\
            "vfmadd231ps 0+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm8\n\t"\
            "vfmadd231ps 64+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm9\n\t"\
            "vfmadd231ps 128+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm10\n\t"\
            "vfmadd231ps 192+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm11\n\t"\
            "vfmadd231ps 512+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm16\n\t"\
            "vfmadd231ps 576+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm17\n\t"\
            "vfmadd231ps 640+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm18\n\t"\
            "vfmadd231ps 704+4*" #K "(%[x])%{1to16%}, %%zmm29, %%zmm19\n\t"\
            "vsubps %%zmm28, %%zmm31, %%zmm28\n\t"\
            "vfmadd231ps 256+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm12\n\t"\
            "vfmadd231ps 320+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm13\n\t"\
            "vfmadd231ps 384+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm14\n\t"\
            "vfmadd231ps 448+4*" #K "(%[x])%{1to16%}, %%zmm28, %%zmm15\n\t"\
            "vsubps %%zmm30, %%zmm28, %%zmm28\n\t"\
            "vfmadd231ps 2112+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm24\n\t"\
            "vfmadd231ps 2240+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm25\n\t"\
            "vfmadd231ps 2368+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm26\n\t"\
            "vfmadd231ps 2496+4*" #K "(%[a])%{1to16%}, %%zmm28, %%zmm27\n\t"
static __attribute__((target("avx512f"),noinline,aligned(64))) void all_seven(const float *a,const float *b,float*c) {
    _Alignas(64) float x[4][64];
    for(int i=0;i<16;i+=4) {
        for(int r=0;r<4;++r) {
            const float*q=a+(i+r)*32;
            __m512 a11=_mm512_loadu_ps(q),a12=_mm512_loadu_ps(q+16),a21=_mm512_loadu_ps(q+512),a22=_mm512_loadu_ps(q+528);
            __m512 s1=_mm512_add_ps(a21,a22),s2=_mm512_sub_ps(s1,a11);
            _mm512_store_ps(x[0]+r*16,s1);_mm512_store_ps(x[1]+r*16,s2);
            _mm512_store_ps(x[2]+r*16,_mm512_sub_ps(a11,a21));_mm512_store_ps(x[3]+r*16,_mm512_sub_ps(a12,s2));
        }
        __asm__ volatile(
            DOT7_SEED(0)
            DOT7_FMA(1)
            DOT7_FMA(2)
            DOT7_FMA(3)
            DOT7_FMA(4)
            DOT7_FMA(5)
            DOT7_FMA(6)
            DOT7_FMA(7)
            DOT7_FMA(8)
            DOT7_FMA(9)
            DOT7_FMA(10)
            DOT7_FMA(11)
            DOT7_FMA(12)
            DOT7_FMA(13)
            DOT7_FMA(14)
            DOT7_FMA(15)
            "vaddps %%zmm4, %%zmm0, %%zmm28\n\t"
            "vaddps %%zmm12, %%zmm0, %%zmm29\n\t"
            "vaddps %%zmm8, %%zmm29, %%zmm30\n\t"
            "vmovups %%zmm28, 0(%[c])\n\t"
            "vaddps %%zmm20, %%zmm30, %%zmm28\n\t"
            "vmovups %%zmm28, 64(%[c])\n\t"
            "vaddps %%zmm16, %%zmm30, %%zmm30\n\t"
            "vmovups %%zmm30, 2112(%[c])\n\t"
            "vaddps %%zmm16, %%zmm29, %%zmm29\n\t"
            "vsubps %%zmm24, %%zmm29, %%zmm29\n\t"
            "vmovups %%zmm29, 2048(%[c])\n\t"
            "vaddps %%zmm5, %%zmm1, %%zmm28\n\t"
            "vaddps %%zmm13, %%zmm1, %%zmm29\n\t"
            "vaddps %%zmm9, %%zmm29, %%zmm30\n\t"
            "vmovups %%zmm28, 128(%[c])\n\t"
            "vaddps %%zmm21, %%zmm30, %%zmm28\n\t"
            "vmovups %%zmm28, 192(%[c])\n\t"
            "vaddps %%zmm17, %%zmm30, %%zmm30\n\t"
            "vmovups %%zmm30, 2240(%[c])\n\t"
            "vaddps %%zmm17, %%zmm29, %%zmm29\n\t"
            "vsubps %%zmm25, %%zmm29, %%zmm29\n\t"
            "vmovups %%zmm29, 2176(%[c])\n\t"
            "vaddps %%zmm6, %%zmm2, %%zmm28\n\t"
            "vaddps %%zmm14, %%zmm2, %%zmm29\n\t"
            "vaddps %%zmm10, %%zmm29, %%zmm30\n\t"
            "vmovups %%zmm28, 256(%[c])\n\t"
            "vaddps %%zmm22, %%zmm30, %%zmm28\n\t"
            "vmovups %%zmm28, 320(%[c])\n\t"
            "vaddps %%zmm18, %%zmm30, %%zmm30\n\t"
            "vmovups %%zmm30, 2368(%[c])\n\t"
            "vaddps %%zmm18, %%zmm29, %%zmm29\n\t"
            "vsubps %%zmm26, %%zmm29, %%zmm29\n\t"
            "vmovups %%zmm29, 2304(%[c])\n\t"
            "vaddps %%zmm7, %%zmm3, %%zmm28\n\t"
            "vaddps %%zmm15, %%zmm3, %%zmm29\n\t"
            "vaddps %%zmm11, %%zmm29, %%zmm30\n\t"
            "vmovups %%zmm28, 384(%[c])\n\t"
            "vaddps %%zmm23, %%zmm30, %%zmm28\n\t"
            "vmovups %%zmm28, 448(%[c])\n\t"
            "vaddps %%zmm19, %%zmm30, %%zmm30\n\t"
            "vmovups %%zmm30, 2496(%[c])\n\t"
            "vaddps %%zmm19, %%zmm29, %%zmm29\n\t"
            "vsubps %%zmm27, %%zmm29, %%zmm29\n\t"
            "vmovups %%zmm29, 2432(%[c])\n\t"
            : : [a] "r"(a+i*32), [b] "r"(b), [x] "r"(x), [c] "r"(c+i*32)
            : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "memory");
    }
}
#undef DOT7_FMA
#undef DOT7_SEED


static __attribute__((target("avx512f"),noinline)) void direct_wide(const float *restrict a,const float *restrict b,float *restrict c) {
    enum { D=32, R=8, V=2, W=32, P=0 };
    for(int col=0;col<D;col+=W) {
        for(int row=0;row<D;row+=R) {
            __m512 sum[R][V];
            for(int r=0;r<R;++r) for(int v=0;v<V;++v)
                sum[r][v]=_mm512_setzero_ps();
            #pragma GCC unroll 4
            for(int k=0;k<D;++k){
            {
                __m512 lo0=_mm512_loadu_ps(b+(k)*D+col+16*0);
                __m512 lo1=_mm512_loadu_ps(b+(k)*D+col+16*1);
                #pragma GCC unroll 16
                for(int r=0;r<R;++r){
                    __m512 x=_mm512_set1_ps(a[(row+r)*D+k]);
                    sum[r][0]=_mm512_fmadd_ps(x,lo0,sum[r][0]);
                    sum[r][1]=_mm512_fmadd_ps(x,lo1,sum[r][1]);
                }
            }
            }
            for(int r=0;r<R;++r)for(int v=0;v<V;++v)
                _mm512_storeu_ps(c+(row+r)*D+col+16*v,sum[r][v]);
        }
    }
}

void __attribute__((aligned(64))) challenge_gemm(const float *a,const float *b,float*c,int m,int n,int k) {
    if (__builtin_expect(((m^32)|(n^32)|(k^32))==0,1) && __builtin_cpu_supports("avx512f")) {
        if (__builtin_cpu_is("amd")) all_seven(a,b,c);
        else direct_wide(a,b,c);
        return;
    }
    packed_seven(a,b,c,m,n,k);
}
