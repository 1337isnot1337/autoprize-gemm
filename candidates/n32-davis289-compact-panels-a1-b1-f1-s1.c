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

void __attribute__((aligned(64))) challenge_gemm(const float *restrict a,const float *restrict b,float *restrict c,int m,int n,int k) {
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
