/* Pair matching depths across the midpoint and alternate the ordinary contributions between those same half-rows. */
/* Davis. Couple k with k+12 for the first 12 depth terms, allowing contiguous SIMD dot products for the shared row and column corrections. */
/* Uses 12 paired depth products and 40 direct outer products, scheduled in a SSSPSSSPSSSSP cycle. S denotes a direct multiply. P denotes a Winograd pair. */
/* Extends kosters, AutoPrize #251, https://autoprize.org/api/submission?id=251. Davis version: striped correction reduction and unrolled packed-panel construction, advance-load paired B vectors during ordinary multiply. */
#include <stddef.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

static float Bp64[64 * 16] __attribute__((aligned(64)));
static float xi64[64] __attribute__((aligned(64)));
static float neg_eta64[16] __attribute__((aligned(64)));

static inline __attribute__((always_inline)) void compute_xi_4rows_k24(
    const float * restrict A, float * restrict out) {
    const __m256 mask=_mm256_castsi256_ps(_mm256_setr_epi32(-1,-1,-1,-1,0,0,0,0));
    __m256 v0=_mm256_mul_ps(_mm256_loadu_ps(A+0),_mm256_loadu_ps(A+32));
    v0=_mm256_fmadd_ps(_mm256_and_ps(mask,_mm256_loadu_ps(A+8)),_mm256_loadu_ps(A+40),v0);
    __m256 v1=_mm256_mul_ps(_mm256_loadu_ps(A+64),_mm256_loadu_ps(A+96));
    v1=_mm256_fmadd_ps(_mm256_and_ps(mask,_mm256_loadu_ps(A+72)),_mm256_loadu_ps(A+104),v1);
    __m256 v2=_mm256_mul_ps(_mm256_loadu_ps(A+128),_mm256_loadu_ps(A+160));
    v2=_mm256_fmadd_ps(_mm256_and_ps(mask,_mm256_loadu_ps(A+136)),_mm256_loadu_ps(A+168),v2);
    __m256 v3=_mm256_mul_ps(_mm256_loadu_ps(A+192),_mm256_loadu_ps(A+224));
    v3=_mm256_fmadd_ps(_mm256_and_ps(mask,_mm256_loadu_ps(A+200)),_mm256_loadu_ps(A+232),v3);
    __m256 a01=_mm256_hadd_ps(v0,v1),a23=_mm256_hadd_ps(v2,v3);
    __m256 all=_mm256_hadd_ps(a01,a23);
    _mm_store_ps(out,_mm_add_ps(_mm256_castps256_ps128(all),_mm256_extractf128_ps(all,1)));
}
static __attribute__((noinline)) void pack_b_and_eta_64(const float *b) {
    const float *bs=b+768, *bt=b;float *dst=Bp64;
    __m256 lo=_mm256_setzero_ps(),hi=lo;
    for(int t=0;t<4;t++) {
        __builtin_memcpy(dst+0,bs+0,64);
        __builtin_memcpy(dst+16,bs+2048,64);
        __builtin_memcpy(dst+32,bs+64,64);
        { __m256 a=_mm256_loadu_ps(bt+0),b=_mm256_loadu_ps(bt+2048);
             __m256 c=_mm256_loadu_ps(bt+8),e=_mm256_loadu_ps(bt+2056);
             _mm256_store_ps(dst+48,a);_mm256_store_ps(dst+56,c);
             _mm256_store_ps(dst+64,b);_mm256_store_ps(dst+72,e);
             lo=_mm256_fnmadd_ps(a,b,lo); hi=_mm256_fnmadd_ps(c,e,hi); }
        __builtin_memcpy(dst+80,bs+2112,64);
        __builtin_memcpy(dst+96,bs+128,64);
        __builtin_memcpy(dst+112,bs+2176,64);
        { __m256 a=_mm256_loadu_ps(bt+64),b=_mm256_loadu_ps(bt+2112);
             __m256 c=_mm256_loadu_ps(bt+72),e=_mm256_loadu_ps(bt+2120);
             _mm256_store_ps(dst+128,a);_mm256_store_ps(dst+136,c);
             _mm256_store_ps(dst+144,b);_mm256_store_ps(dst+152,e);
             lo=_mm256_fnmadd_ps(a,b,lo); hi=_mm256_fnmadd_ps(c,e,hi); }
        __builtin_memcpy(dst+160,bs+192,64);
        __builtin_memcpy(dst+176,bs+2240,64);
        __builtin_memcpy(dst+192,bs+256,64);
        __builtin_memcpy(dst+208,bs+2304,64);
        { __m256 a=_mm256_loadu_ps(bt+128),b=_mm256_loadu_ps(bt+2176);
             __m256 c=_mm256_loadu_ps(bt+136),e=_mm256_loadu_ps(bt+2184);
             _mm256_store_ps(dst+224,a);_mm256_store_ps(dst+232,c);
             _mm256_store_ps(dst+240,b);_mm256_store_ps(dst+248,e);
             lo=_mm256_fnmadd_ps(a,b,lo); hi=_mm256_fnmadd_ps(c,e,hi); }
        bs+=320;bt+=192;dst+=256;
    }

    _mm256_store_ps(neg_eta64,lo);_mm256_store_ps(neg_eta64+8,hi);
}
#define STD64_K(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #oa "(%[as]),     %%ymm12\n\t" \
    "vbroadcastss " #oa "+256(%[as]), %%ymm13\n\t" \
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

#define TRK64_ROW(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[at]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+128(%[at]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define TRK64_PAIR(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vmovaps " #ob "+64(%[bp]), %%ymm10\n\t" \
    "vmovaps " #ob "+96(%[bp]), %%ymm11\n\t" \
    TRK64_ROW(  0, oa, "ymm0", "ymm1") \
    TRK64_ROW(256, oa, "ymm2", "ymm3") \
    TRK64_ROW(512, oa, "ymm4", "ymm5") \
    TRK64_ROW(768, oa, "ymm6", "ymm7")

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
        for (int i = 0; i < 64; i += 4) compute_xi_4rows_k24(A + i * 64, xi64 + i);

        #pragma GCC unroll 1
        for (int jc = 0; jc < 64; jc += 16) {
            pack_b_and_eta_64(B + jc);
            const float *at = A, *as = A + 12, *bp = Bp64, *xp = xi64;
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
                "movq $4, %[gcnt]\n\t"
                ".p2align 5\n\t" "1:\n\t"
                STD64_K(0,0)
                STD64_K(128,64)
                BOTH_64(4,128,0,192)
                STD64_K(132,320)
                STD64_K(8,384)
                BOTH_64(136,448,4,512)
                STD64_K(12,640)
                STD64_K(140,704)
                STD64_K(16,768)
                BOTH_64(144,832,8,896)
                "addq $12, %[at]\n\t" "addq $20, %[as]\n\t" "addq $1024, %[bp]\n\t"
                "decq %[gcnt]\n\t" "jnz 1b\n\t"

                "vmovups %%ymm0,   0(%[cp])\n\t" "vmovups %%ymm1,  32(%[cp])\n\t"
                "vmovups %%ymm2, 256(%[cp])\n\t" "vmovups %%ymm3, 288(%[cp])\n\t"
                "vmovups %%ymm4, 512(%[cp])\n\t" "vmovups %%ymm5, 544(%[cp])\n\t"
                "vmovups %%ymm6, 768(%[cp])\n\t" "vmovups %%ymm7, 800(%[cp])\n\t"
                "addq $976, %[at]\n\t" "addq $944, %[as]\n\t" "subq $4096, %[bp]\n\t"
                "addq $16,  %[xp]\n\t" "addq $1024, %[cp]\n\t"
                "decq %[icnt]\n\t" "jnz 2b\n\t"
                : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [xp] "+r"(xp), [cp] "+r"(cp), [icnt] "+r"(icnt), [gcnt] "+r"(gcnt)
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
