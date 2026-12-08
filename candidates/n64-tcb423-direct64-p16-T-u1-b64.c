/* Adapted from tcb_dna, AutoPrize entry 423: https://autoprize.org/api/submission?id=423
   Adapts the two-standard-product lookahead to a 64-depth tile with 16 paired products, in a SSP arithmetic pattern. */
/* Extends kosters, AutoPrize #251, https://autoprize.org/api/submission?id=251. Davis version: striped correction reduction and unrolled packed-panel construction, advance-load paired B vectors during ordinary multiply. */
#include <stddef.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

static float Bp64[64 * 16] __attribute__((aligned(64)));
static float xi64[64] __attribute__((aligned(64)));
static float neg_eta64[16] __attribute__((aligned(64)));

static inline __attribute__((always_inline)) void compute_xi_4rows_k32(
    const float * restrict A, float * restrict out) {
    __m256 p01=_mm256_setzero_ps(),p23=p01;
    for(int k=0;k<32;k+=8) {
        __m256 a0=_mm256_loadu_ps(A+k),a1=_mm256_loadu_ps(A+64+k);
        __m256 a2=_mm256_loadu_ps(A+128+k),a3=_mm256_loadu_ps(A+192+k);
        p01=_mm256_fmadd_ps(_mm256_shuffle_ps(a0,a1,0x88),_mm256_shuffle_ps(a0,a1,0xDD),p01);
        p23=_mm256_fmadd_ps(_mm256_shuffle_ps(a2,a3,0x88),_mm256_shuffle_ps(a2,a3,0xDD),p23);
    }
    __m128 x=_mm_add_ps(_mm256_castps256_ps128(p01),_mm256_extractf128_ps(p01,1));
    __m128 y=_mm_add_ps(_mm256_castps256_ps128(p23),_mm256_extractf128_ps(p23,1));
    _mm_store_ps(out,_mm_add_ps(_mm_shuffle_ps(x,y,0x88),_mm_shuffle_ps(x,y,0xDD)));
    for(int r=0;r<4;++r) for(int k=32;k<32;k+=2)out[r]+=A[r*64+k]*A[r*64+k+1];
}
static __attribute__((noinline)) void pack_b_and_eta_64(const float *b) {
    const float *bt=b,*bs=b+2048;float *dst=Bp64;
    __m256 lo=_mm256_setzero_ps(),hi=lo;
    for(int g=0;g<16;++g) {
            __builtin_memcpy(dst+0,bs+0,64);
            __builtin_memcpy(dst+16,bs+64,64);
            {
                __m256 x0=_mm256_loadu_ps(bt+0),y0=_mm256_loadu_ps(bt+64);
                _mm256_store_ps(dst+32,x0);_mm256_store_ps(dst+48,y0);lo=_mm256_fnmadd_ps(x0,y0,lo);
                __m256 x1=_mm256_loadu_ps(bt+8),y1=_mm256_loadu_ps(bt+72);
                _mm256_store_ps(dst+40,x1);_mm256_store_ps(dst+56,y1);hi=_mm256_fnmadd_ps(x1,y1,hi);
            }
        bt+=128;bs+=128;dst+=64;
    }

    _mm256_store_ps(neg_eta64,lo);_mm256_store_ps(neg_eta64+8,hi);
}
#define STD128_K(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #oa "(%[as]),      %%ymm12\n\t" \
    "vbroadcastss " #oa "+256(%[as]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #oa "+512(%[as]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #oa "+768(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"

#define TRK128_ROW(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[at]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+4(%[at]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define SSP_128(sa0, so0, sa1, so1, pa, po) \
    "vmovaps " #so0 "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #so0 "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #sa0 "(%[as]),      %%ymm12\n\t" \
    "vbroadcastss " #sa0 "+256(%[as]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #sa0 "+512(%[as]), %%ymm14\n\t" \
    "vmovaps " #so1 "(%[bp]),    %%ymm10\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #sa0 "+768(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vmovaps " #so1 "+32(%[bp]), %%ymm11\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss " #sa1 "(%[as]),      %%ymm12\n\t" \
    "vbroadcastss " #sa1 "+256(%[as]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #sa1 "+512(%[as]), %%ymm14\n\t" \
    "vmovaps " #po "(%[bp]),    %%ymm8\n\t" \
    "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #sa1 "+768(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t" \
    "vmovaps " #po "+32(%[bp]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t" \
    "vmovaps " #po "+64(%[bp]), %%ymm10\n\t" \
    "vmovaps " #po "+96(%[bp]), %%ymm11\n\t" \
    TRK128_ROW(   0, pa, "ymm0", "ymm1") \
    TRK128_ROW( 256, pa, "ymm2", "ymm3") \
    TRK128_ROW(512, pa, "ymm4", "ymm5") \
    TRK128_ROW(768, pa, "ymm6", "ymm7")

#define TRK64_PAIR(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vmovaps " #ob "+64(%[bp]), %%ymm10\n\t" \
    "vmovaps " #ob "+96(%[bp]), %%ymm11\n\t" \
    TRK128_ROW(  0, oa, "ymm0", "ymm1") \
    TRK128_ROW(256, oa, "ymm2", "ymm3") \
    TRK128_ROW(512, oa, "ymm4", "ymm5") \
    TRK128_ROW(768, oa, "ymm6", "ymm7")

#define BOTH_64(sa,so,pa,po) \
    "vmovaps " #so "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #so "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #sa "(%[as]),     %%ymm12\n\t" \
    "vbroadcastss " #sa "+256(%[as]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #sa "+512(%[as]), %%ymm14\n\t" \
    "vmovaps " #po "+64(%[bp]), %%ymm10\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #sa "+768(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vmovaps " #po "+96(%[bp]), %%ymm11\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vmovaps " #po "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #po "+32(%[bp]), %%ymm9\n\t" \
    TRK128_ROW(  0, pa, "ymm0", "ymm1") \
    TRK128_ROW(256, pa, "ymm2", "ymm3") \
    TRK128_ROW(512, pa, "ymm4", "ymm5") \
    TRK128_ROW(768, pa, "ymm6", "ymm7")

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
        for (int i = 0; i < 64; i += 4) compute_xi_4rows_k32(A + i * 64, xi64 + i);

        #pragma GCC unroll 1
        for (int jc = 0; jc < 64; jc += 16) {
            pack_b_and_eta_64(B + jc);
            const float *at = A, *as = A + 32, *bp = Bp64+16, *xp = xi64;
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
                "movq $16, %[gcnt]\n\t"
                ".p2align 5\n\t" "1:\n\t"
                SSP_128(0,-64,4,0,0,64)
                "addq $8, %[at]\n\t" "addq $8, %[as]\n\t" "addq $256, %[bp]\n\t"
                "decq %[gcnt]\n\t" "jnz 1b\n\t"

                "vmovups %%ymm0,   0(%[cp])\n\t" "vmovups %%ymm1,  32(%[cp])\n\t"
                "vmovups %%ymm2, 256(%[cp])\n\t" "vmovups %%ymm3, 288(%[cp])\n\t"
                "vmovups %%ymm4, 512(%[cp])\n\t" "vmovups %%ymm5, 544(%[cp])\n\t"
                "vmovups %%ymm6, 768(%[cp])\n\t" "vmovups %%ymm7, 800(%[cp])\n\t"
                "addq $896, %[at]\n\t" "addq $896, %[as]\n\t" "subq $4096, %[bp]\n\t"
                "addq $16,  %[xp]\n\t" "addq $1024, %[cp]\n\t"
                "decq %[icnt]\n\t" "jnz 2b\n\t"
                : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [xp] "+&r"(xp), [cp] "+&r"(cp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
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
