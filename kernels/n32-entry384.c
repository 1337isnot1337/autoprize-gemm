/* 1337isnot1337, derived from our winning 16x16 schedule, AutoPrize #289.
 * https://autoprize.org/api/submission?id=289
 * Encode A21 as A21+A22 and B12 as B12-B11 for a rank-seven block product.
 * Reconstruct quadrants in-place while each 4x16 product is still in registers. */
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

#define DOT16(AS,BS,BO) \
        "vmovups 0*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 0*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vbroadcastss 3*4*" #AS " + 0-128(%[a]), %%ymm14\n\t"\
        "vbroadcastss 0*4*" #AS " + 0-128(%[a]), %%ymm15\n\t"\
        "vmulps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vmulps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 0-128(%[a]), %%ymm14\n\t"\
        "vmovups 1*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 1*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vmulps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vmulps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 0-128(%[a]), %%ymm15\n\t"\
        "vmulps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vmulps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 4-128(%[a]), %%ymm14\n\t"\
        "vmulps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vmulps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 4-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 4-128(%[a]), %%ymm14\n\t"\
        "vmovups 2*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 2*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 4-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 8-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 8-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 8-128(%[a]), %%ymm14\n\t"\
        "vmovups 3*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 3*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 8-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 12-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 12-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 12-128(%[a]), %%ymm14\n\t"\
        "vmovups 4*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 4*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 12-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 16-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 16-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 16-128(%[a]), %%ymm14\n\t"\
        "vmovups 5*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 5*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 16-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 20-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 20-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 20-128(%[a]), %%ymm14\n\t"\
        "vmovups 6*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 6*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 20-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 24-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 24-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 24-128(%[a]), %%ymm14\n\t"\
        "vmovups 7*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 7*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 24-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 28-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 28-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 28-128(%[a]), %%ymm14\n\t"\
        "vmovups 8*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 8*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 28-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 32-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 32-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 32-128(%[a]), %%ymm14\n\t"\
        "vmovups 9*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 9*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 32-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 36-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 36-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 36-128(%[a]), %%ymm14\n\t"\
        "vmovups 10*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 10*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 36-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 40-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 40-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 40-128(%[a]), %%ymm14\n\t"\
        "vmovups 11*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 11*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 40-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 44-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 44-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 44-128(%[a]), %%ymm14\n\t"\
        "vmovups 12*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 12*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 44-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 48-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 48-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 48-128(%[a]), %%ymm14\n\t"\
        "vmovups 13*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 13*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 48-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 52-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 52-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 52-128(%[a]), %%ymm14\n\t"\
        "vmovups 14*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm8\n\t"\
        "vmovups 14*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 52-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 56-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 56-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 56-128(%[a]), %%ymm14\n\t"\
        "vmovups 15*4*" #BS " + 4*" #BO " + 0-128(%[b]), %%ymm10\n\t"\
        "vmovups 15*4*" #BS " + 4*" #BO " + 32-128(%[b]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 56-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 3*4*" #AS " + 60-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss 0*4*" #AS " + 60-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss 2*4*" #AS " + 60-128(%[a]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 1*4*" #AS " + 60-128(%[a]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"

void __attribute__((aligned(64))) challenge_gemm(const float *restrict a,const float *restrict b,float *restrict c,int m,int n,int k) {
    if(__builtin_expect((m^32)|(n^32)|(k^32),0)){rectangular(a,b,c,m,n,k);return;}
    _Alignas(64) float x[7][64];
    _Alignas(64) float y[7][256];
    for(int i=0;i<16;++i) for(int j=0;j<16;++j){
        int off=i*32+j,q=i*16+j;
        float b11=b[off],b12=b[off+16],b21=b[off+512],b22=b[off+528];
        float t1=b12-b11,t2=b22-t1;
        y[2][q]=t1;y[3][q]=t2;y[4][q]=b22-b12;y[6][q]=t2-b21;
    }
    for(int i=0;i<16;i+=4){
        for(int r=0;r<4;++r) for(int j=0;j<16;++j){
            int off=(i+r)*32+j,q=r*16+j;
            float a11=a[off],a12=a[off+16],a21=a[off+512],a22=a[off+528],s1=a21+a22,s2=s1-a11;
            x[0][q]=s1;x[1][q]=s2;x[2][q]=a11-a21;x[3][q]=a12-s2;
        }
        __asm__ volatile(
            DOT16(32,32,0)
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
            DOT16(16,16,0)
            "vaddps 256(%[c]), %%ymm6, %%ymm8\n\t"
            "vmovups %%ymm8, 2368(%[c])\n\t"
            "vmovups %%ymm6, 2304(%[c])\n\t"
            "vaddps 288(%[c]), %%ymm7, %%ymm8\n\t"
            "vmovups %%ymm8, 2400(%[c])\n\t"
            "vmovups %%ymm7, 2336(%[c])\n\t"
            "vaddps -128(%[c]), %%ymm0, %%ymm8\n\t"
            "vmovups %%ymm8, 1984(%[c])\n\t"
            "vmovups %%ymm0, 1920(%[c])\n\t"
            "vaddps -96(%[c]), %%ymm1, %%ymm8\n\t"
            "vmovups %%ymm8, 2016(%[c])\n\t"
            "vmovups %%ymm1, 1952(%[c])\n\t"
            "vaddps 128(%[c]), %%ymm4, %%ymm8\n\t"
            "vmovups %%ymm8, 2240(%[c])\n\t"
            "vmovups %%ymm4, 2176(%[c])\n\t"
            "vaddps 160(%[c]), %%ymm5, %%ymm8\n\t"
            "vmovups %%ymm8, 2272(%[c])\n\t"
            "vmovups %%ymm5, 2208(%[c])\n\t"
            "vaddps 0(%[c]), %%ymm2, %%ymm8\n\t"
            "vmovups %%ymm8, 2112(%[c])\n\t"
            "vmovups %%ymm2, 2048(%[c])\n\t"
            "vaddps 32(%[c]), %%ymm3, %%ymm8\n\t"
            "vmovups %%ymm8, 2144(%[c])\n\t"
            "vmovups %%ymm3, 2080(%[c])\n\t"
            : : [a] "r"((size_t)(x[0])+128), [b] "r"((size_t)(y[2])+128), [c] "r"((size_t)(c+i*32)+128)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
        __asm__ volatile(
            DOT16(32,32,512)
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
            DOT16(16,16,0)
            "vaddps 2368(%[c]), %%ymm6, %%ymm8\n\t"
            "vmovups %%ymm8, 2368(%[c])\n\t"
            "vaddps 2400(%[c]), %%ymm7, %%ymm8\n\t"
            "vmovups %%ymm8, 2400(%[c])\n\t"
            "vaddps 1984(%[c]), %%ymm0, %%ymm8\n\t"
            "vmovups %%ymm8, 1984(%[c])\n\t"
            "vaddps 2016(%[c]), %%ymm1, %%ymm8\n\t"
            "vmovups %%ymm8, 2016(%[c])\n\t"
            "vaddps 2240(%[c]), %%ymm4, %%ymm8\n\t"
            "vmovups %%ymm8, 2240(%[c])\n\t"
            "vaddps 2272(%[c]), %%ymm5, %%ymm8\n\t"
            "vmovups %%ymm8, 2272(%[c])\n\t"
            "vaddps 2112(%[c]), %%ymm2, %%ymm8\n\t"
            "vmovups %%ymm8, 2112(%[c])\n\t"
            "vaddps 2144(%[c]), %%ymm3, %%ymm8\n\t"
            "vmovups %%ymm8, 2144(%[c])\n\t"
            : : [a] "r"((size_t)(x[1])+128), [b] "r"((size_t)(y[3])+128), [c] "r"((size_t)(c+i*32)+128)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
        __asm__ volatile(
            DOT16(16,16,0)
            "vaddps 2368(%[c]), %%ymm6, %%ymm8\n\t"
            "vmovups %%ymm8, 2368(%[c])\n\t"
            "vmovups %%ymm6, 320(%[c])\n\t"
            "vaddps 2400(%[c]), %%ymm7, %%ymm8\n\t"
            "vmovups %%ymm8, 2400(%[c])\n\t"
            "vmovups %%ymm7, 352(%[c])\n\t"
            "vaddps 1984(%[c]), %%ymm0, %%ymm8\n\t"
            "vmovups %%ymm8, 1984(%[c])\n\t"
            "vmovups %%ymm0, -64(%[c])\n\t"
            "vaddps 2016(%[c]), %%ymm1, %%ymm8\n\t"
            "vmovups %%ymm8, 2016(%[c])\n\t"
            "vmovups %%ymm1, -32(%[c])\n\t"
            "vaddps 2240(%[c]), %%ymm4, %%ymm8\n\t"
            "vmovups %%ymm8, 2240(%[c])\n\t"
            "vmovups %%ymm4, 192(%[c])\n\t"
            "vaddps 2272(%[c]), %%ymm5, %%ymm8\n\t"
            "vmovups %%ymm8, 2272(%[c])\n\t"
            "vmovups %%ymm5, 224(%[c])\n\t"
            "vaddps 2112(%[c]), %%ymm2, %%ymm8\n\t"
            "vmovups %%ymm8, 2112(%[c])\n\t"
            "vmovups %%ymm2, 64(%[c])\n\t"
            "vaddps 2144(%[c]), %%ymm3, %%ymm8\n\t"
            "vmovups %%ymm8, 2144(%[c])\n\t"
            "vmovups %%ymm3, 96(%[c])\n\t"
            : : [a] "r"((size_t)(x[2])+128), [b] "r"((size_t)(y[4])+128), [c] "r"((size_t)(c+i*32)+128)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
        __asm__ volatile(
            DOT16(16,32,528)
            "vsubps 320(%[c]), %%ymm6, %%ymm8\n\t"
            "vaddps 2368(%[c]), %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, 320(%[c])\n\t"
            "vsubps 352(%[c]), %%ymm7, %%ymm8\n\t"
            "vaddps 2400(%[c]), %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, 352(%[c])\n\t"
            "vsubps -64(%[c]), %%ymm0, %%ymm8\n\t"
            "vaddps 1984(%[c]), %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, -64(%[c])\n\t"
            "vsubps -32(%[c]), %%ymm1, %%ymm8\n\t"
            "vaddps 2016(%[c]), %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, -32(%[c])\n\t"
            "vsubps 192(%[c]), %%ymm4, %%ymm8\n\t"
            "vaddps 2240(%[c]), %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, 192(%[c])\n\t"
            "vsubps 224(%[c]), %%ymm5, %%ymm8\n\t"
            "vaddps 2272(%[c]), %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, 224(%[c])\n\t"
            "vsubps 64(%[c]), %%ymm2, %%ymm8\n\t"
            "vaddps 2112(%[c]), %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, 64(%[c])\n\t"
            "vsubps 96(%[c]), %%ymm3, %%ymm8\n\t"
            "vaddps 2144(%[c]), %%ymm8, %%ymm8\n\t"
            "vmovups %%ymm8, 96(%[c])\n\t"
            : : [a] "r"((size_t)(x[3])+128), [b] "r"((size_t)(b)+128), [c] "r"((size_t)(c+i*32)+128)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
        __asm__ volatile(
            DOT16(32,16,0)
            "vaddps 2304(%[c]), %%ymm6, %%ymm8\n\t"
            "vmovups 2368(%[c]), %%ymm9\n\t"
            "vsubps %%ymm8, %%ymm9, %%ymm8\n\t"
            "vmovups %%ymm8, 2304(%[c])\n\t"
            "vaddps 2336(%[c]), %%ymm7, %%ymm8\n\t"
            "vmovups 2400(%[c]), %%ymm9\n\t"
            "vsubps %%ymm8, %%ymm9, %%ymm8\n\t"
            "vmovups %%ymm8, 2336(%[c])\n\t"
            "vaddps 1920(%[c]), %%ymm0, %%ymm8\n\t"
            "vmovups 1984(%[c]), %%ymm9\n\t"
            "vsubps %%ymm8, %%ymm9, %%ymm8\n\t"
            "vmovups %%ymm8, 1920(%[c])\n\t"
            "vaddps 1952(%[c]), %%ymm1, %%ymm8\n\t"
            "vmovups 2016(%[c]), %%ymm9\n\t"
            "vsubps %%ymm8, %%ymm9, %%ymm8\n\t"
            "vmovups %%ymm8, 1952(%[c])\n\t"
            "vaddps 2176(%[c]), %%ymm4, %%ymm8\n\t"
            "vmovups 2240(%[c]), %%ymm9\n\t"
            "vsubps %%ymm8, %%ymm9, %%ymm8\n\t"
            "vmovups %%ymm8, 2176(%[c])\n\t"
            "vaddps 2208(%[c]), %%ymm5, %%ymm8\n\t"
            "vmovups 2272(%[c]), %%ymm9\n\t"
            "vsubps %%ymm8, %%ymm9, %%ymm8\n\t"
            "vmovups %%ymm8, 2208(%[c])\n\t"
            "vaddps 2048(%[c]), %%ymm2, %%ymm8\n\t"
            "vmovups 2112(%[c]), %%ymm9\n\t"
            "vsubps %%ymm8, %%ymm9, %%ymm8\n\t"
            "vmovups %%ymm8, 2048(%[c])\n\t"
            "vaddps 2080(%[c]), %%ymm3, %%ymm8\n\t"
            "vmovups 2144(%[c]), %%ymm9\n\t"
            "vsubps %%ymm8, %%ymm9, %%ymm8\n\t"
            "vmovups %%ymm8, 2080(%[c])\n\t"
            : : [a] "r"((size_t)(a+i*32+528)+128), [b] "r"((size_t)(y[6])+128), [c] "r"((size_t)(c+i*32)+128)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
    }
}

#undef DOT16
