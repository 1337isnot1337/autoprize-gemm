/* The complete four-depth A quartet is retained for selected rows until both ordinary products and both factors of the Winograd product have consumed it. */
/* Davis. Each natural four-depth group has one Winograd pair and two ordinary outer products. It shares a compact left pointer across both types of term. */
/* Extends kosters, AutoPrize #251, https://autoprize.org/api/submission?id=251. Davis version: striped correction reduction and unrolled packed-panel construction, advance-load paired B vectors during ordinary multiply. */
#include <stddef.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

static float Bp64[64 * 16] __attribute__((aligned(64)));
static float xi64[64] __attribute__((aligned(64)));
static float neg_eta64[16] __attribute__((aligned(64)));

static inline void corr4(const float *a,float *dst) {
       __m256 sum=_mm256_setzero_ps();
       for(int k=0;k<64;k+=8){
           __m256 a0=_mm256_loadu_ps(a+k),a1=_mm256_loadu_ps(a+64+k);
           __m256 a2=_mm256_loadu_ps(a+128+k),a3=_mm256_loadu_ps(a+192+k);
           __m256 x=_mm256_unpacklo_ps(a0,a1),y=_mm256_unpacklo_ps(a2,a3);
           __m256 left=_mm256_shuffle_ps(x,y,0x44),right=_mm256_shuffle_ps(x,y,0xee);
           sum=_mm256_fmadd_ps(left,right,sum);
       }
       _mm_storeu_ps(dst,_mm_add_ps(_mm256_castps256_ps128(sum),_mm256_extractf128_ps(sum,1)));
}
static __attribute__((noinline)) void colpanel(const float *b){
      __m256 e0[2]={0},e1[2]={0};
      for(int k=0;k<64;k+=4){
        __m256 x=_mm256_loadu_ps(b+64*k),y=_mm256_loadu_ps(b+64*k+8);
        __m256 z=_mm256_loadu_ps(b+64*(k+1)),w=_mm256_loadu_ps(b+64*(k+1)+8);
        int q=(k/4)%2;
        e0[q]=_mm256_fnmadd_ps(x,z,e0[q]);e1[q]=_mm256_fnmadd_ps(y,w,e1[q]);
      }
      for(int q=1;q<2;++q){e0[0]=_mm256_add_ps(e0[0],e0[q]);e1[0]=_mm256_add_ps(e1[0],e1[q]);}
      _mm256_store_ps(neg_eta64,e0[0]);_mm256_store_ps(neg_eta64+8,e1[0]);
}
#define STD64_K(oa, ob) \
    "vmovups " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovups " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #oa "(%[at]),     %%ymm12\n\t" \
    "vbroadcastss " #oa "+256(%[at]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #oa "+512(%[at]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #oa "+768(%[at]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"

#define TRK64_ROW(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[at]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+4(%[at]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define TRK64_PAIR(oa, ob) \
    "vmovups " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovups " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vmovups " #ob "+256(%[bp]), %%ymm10\n\t" \
    "vmovups " #ob "+288(%[bp]), %%ymm11\n\t" \
    TRK64_ROW(  0, oa, "ymm0", "ymm1") \
    TRK64_ROW(256, oa, "ymm2", "ymm3") \
    TRK64_ROW(512, oa, "ymm4", "ymm5") \
    TRK64_ROW(768, oa, "ymm6", "ymm7")

#define BOTH_64(sa,so,pa,po) \
    "vmovups " #so "(%[bp]),    %%ymm8\n\t" \
    "vmovups " #so "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #sa "(%[at]),     %%ymm12\n\t" \
    "vbroadcastss " #sa "+256(%[at]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #sa "+512(%[at]), %%ymm14\n\t" \
    "vmovups " #po "+256(%[bp]), %%ymm10\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #sa "+768(%[at]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vmovups " #po "+288(%[bp]), %%ymm11\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vmovups " #po "(%[bp]),    %%ymm8\n\t" \
    "vmovups " #po "+32(%[bp]), %%ymm9\n\t" \
    TRK64_ROW(  0, pa, "ymm0", "ymm1") \
    TRK64_ROW(256, pa, "ymm2", "ymm3") \
    TRK64_ROW(512, pa, "ymm4", "ymm5") \
    TRK64_ROW(768, pa, "ymm6", "ymm7")

#endif

static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        float *ci = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) ci[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = A[(size_t)i * K + k];
            const float *bk = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
        }
    }
}

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C, int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 64) | (N ^ 64) | (K ^ 64)) == 0, 1)) {
        for (int i = 0; i < 64; i += 4) corr4(A + i * 64, xi64 + i);

        #pragma GCC unroll 1
        for (int jc = 0; jc < 64; jc += 16) {
            colpanel(B + jc);
            const float *at = A, *bp = B+jc, *xp = xi64;
            float *cp = C + jc;
            ptrdiff_t icnt = 16, gcnt = 0;
            __asm__ __volatile__ (
                ".p2align 5\n\t" "2:\n\t"
                "vmovaps   0(%[ne]), %%ymm8\n\t"  "vmovaps  32(%[ne]), %%ymm9\n\t"
                "vbroadcastss  0(%[xp]), %%ymm12\n\t" "vbroadcastss  4(%[xp]), %%ymm13\n\t"
                "vsubps %%ymm12, %%ymm8, %%ymm0\n\t" "vsubps %%ymm12, %%ymm9, %%ymm1\n\t"
                "vbroadcastss  8(%[xp]), %%ymm14\n\t"
                "vsubps %%ymm13, %%ymm8, %%ymm2\n\t" "vsubps %%ymm13, %%ymm9, %%ymm3\n\t"
                "vbroadcastss 12(%[xp]), %%ymm15\n\t"
                "vsubps %%ymm14, %%ymm8, %%ymm4\n\t" "vsubps %%ymm14, %%ymm9, %%ymm5\n\t"
                "vsubps %%ymm15, %%ymm8, %%ymm6\n\t" "vsubps %%ymm15, %%ymm9, %%ymm7\n\t"
                "movq $8, %[gcnt]\n\t" ".p2align 5\n\t" "1:\n\t"
                "vbroadcastf128 512(%[at]), %%ymm10\n\t"
                "vbroadcastf128 768(%[at]), %%ymm11\n\t"
                "vmovups 768(%[bp]), %%ymm8\n\t"
                "vmovups 800(%[bp]), %%ymm9\n\t"
                "vpermilps $255, %%ymm10, %%ymm14\n\t"
                "vpermilps $255, %%ymm11, %%ymm15\n\t"
                "vbroadcastss 12(%[at]), %%ymm12\n\t"
                "vbroadcastss 268(%[at]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
                "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
                "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
                "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
                "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
                "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
                "vmovups 512(%[bp]), %%ymm8\n\t"
                "vmovups 544(%[bp]), %%ymm9\n\t"
                "vpermilps $170, %%ymm10, %%ymm14\n\t"
                "vpermilps $170, %%ymm11, %%ymm15\n\t"
                "vbroadcastss 8(%[at]), %%ymm12\n\t"
                "vbroadcastss 264(%[at]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
                "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
                "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
                "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
                "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
                "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
                "vpermilps $0, %%ymm10, %%ymm12\n\t"
                "vpermilps $85, %%ymm10, %%ymm13\n\t"
                "vpermilps $0, %%ymm11, %%ymm14\n\t"
                "vpermilps $85, %%ymm11, %%ymm15\n\t"
                "vmovups 0(%[bp]), %%ymm8\n\t"
                "vmovups 256(%[bp]), %%ymm10\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm9\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm11\n\t"
                "vfmadd231ps %%ymm11, %%ymm9, %%ymm4\n\t"
                "vaddps 288(%[bp]), %%ymm12, %%ymm12\n\t"
                "vaddps 32(%[bp]), %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
                "vmovups 32(%[bp]), %%ymm9\n\t"
                "vmovups 288(%[bp]), %%ymm11\n\t"
                "vaddps %%ymm10, %%ymm14, %%ymm12\n\t"
                "vaddps %%ymm8, %%ymm15, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm6\n\t"
                "vaddps %%ymm11, %%ymm14, %%ymm14\n\t"
                "vaddps %%ymm9, %%ymm15, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
                "vbroadcastss 0(%[at]), %%ymm12\n\t"
                "vbroadcastss 4(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t"
                "vbroadcastss 256(%[at]), %%ymm12\n\t"
                "vbroadcastss 260(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t"
                "vbroadcastf128 528(%[at]), %%ymm10\n\t"
                "vbroadcastf128 784(%[at]), %%ymm11\n\t"
                "vmovups 1792(%[bp]), %%ymm8\n\t"
                "vmovups 1824(%[bp]), %%ymm9\n\t"
                "vpermilps $255, %%ymm10, %%ymm14\n\t"
                "vpermilps $255, %%ymm11, %%ymm15\n\t"
                "vbroadcastss 28(%[at]), %%ymm12\n\t"
                "vbroadcastss 284(%[at]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
                "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
                "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
                "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
                "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
                "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
                "vmovups 1536(%[bp]), %%ymm8\n\t"
                "vmovups 1568(%[bp]), %%ymm9\n\t"
                "vpermilps $170, %%ymm10, %%ymm14\n\t"
                "vpermilps $170, %%ymm11, %%ymm15\n\t"
                "vbroadcastss 24(%[at]), %%ymm12\n\t"
                "vbroadcastss 280(%[at]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
                "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
                "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
                "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
                "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
                "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
                "vpermilps $0, %%ymm10, %%ymm12\n\t"
                "vpermilps $85, %%ymm10, %%ymm13\n\t"
                "vpermilps $0, %%ymm11, %%ymm14\n\t"
                "vpermilps $85, %%ymm11, %%ymm15\n\t"
                "vmovups 1024(%[bp]), %%ymm8\n\t"
                "vmovups 1280(%[bp]), %%ymm10\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm9\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm11\n\t"
                "vfmadd231ps %%ymm11, %%ymm9, %%ymm4\n\t"
                "vaddps 1312(%[bp]), %%ymm12, %%ymm12\n\t"
                "vaddps 1056(%[bp]), %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
                "vmovups 1056(%[bp]), %%ymm9\n\t"
                "vmovups 1312(%[bp]), %%ymm11\n\t"
                "vaddps %%ymm10, %%ymm14, %%ymm12\n\t"
                "vaddps %%ymm8, %%ymm15, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm6\n\t"
                "vaddps %%ymm11, %%ymm14, %%ymm14\n\t"
                "vaddps %%ymm9, %%ymm15, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm7\n\t"
                "vbroadcastss 16(%[at]), %%ymm12\n\t"
                "vbroadcastss 20(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t"
                "vbroadcastss 272(%[at]), %%ymm12\n\t"
                "vbroadcastss 276(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t"
                "addq $32, %[at]\n\t" "addq $2048, %[bp]\n\t"
                "decq %[gcnt]\n\t" "jnz 1b\n\t"
                
                "vmovups %%ymm0,   0(%[cp])\n\t" "vmovups %%ymm1,  32(%[cp])\n\t"
                "vmovups %%ymm2, 256(%[cp])\n\t" "vmovups %%ymm3, 288(%[cp])\n\t"
                "vmovups %%ymm4, 512(%[cp])\n\t" "vmovups %%ymm5, 544(%[cp])\n\t"
                "vmovups %%ymm6, 768(%[cp])\n\t" "vmovups %%ymm7, 800(%[cp])\n\t"
                "addq $768, %[at]\n\t" "subq $16384, %[bp]\n\t"
                "addq $16,  %[xp]\n\t" "addq $1024, %[cp]\n\t"
                "decq %[icnt]\n\t" "jnz 2b\n\t"
                : [at] "+r"(at), [bp] "+r"(bp), [xp] "+r"(xp), [cp] "+r"(cp), [icnt] "+r"(icnt), [gcnt] "+r"(gcnt)
                : [ne] "r"(neg_eta64)
                : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
            );
        }
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
