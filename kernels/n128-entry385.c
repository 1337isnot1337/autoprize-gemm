/* Uses 28 paired depth products and 72 direct outer products, scheduled in a SSPSSPS cycle. S denotes a direct multiply. P denotes a Winograd pair. */
/* Extends rpinho, AutoPrize #155, https://autoprize.org/api/submission?id=155. Davis version: striped correction reduction and unrolled packed-panel construction, advance-load paired B vectors during ordinary multiply. */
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

#if defined(__AVX2__) && defined(__FMA__)

static float Bp128[128 * 16] __attribute__((aligned(64)));
static float xi128[128] __attribute__((aligned(64)));
static float neg_eta128[16] __attribute__((aligned(64)));

static inline __attribute__((always_inline)) void compute_xi_4rows_k56(
    const float * restrict A, float * restrict out) {
    __m256 p01=_mm256_setzero_ps(),p23=p01;
    for(int k=0;k<56;k+=8) {
        __m256 a0=_mm256_loadu_ps(A+k),a1=_mm256_loadu_ps(A+128+k);
        __m256 a2=_mm256_loadu_ps(A+256+k),a3=_mm256_loadu_ps(A+384+k);
        p01=_mm256_fmadd_ps(_mm256_shuffle_ps(a0,a1,0x88),_mm256_shuffle_ps(a0,a1,0xDD),p01);
        p23=_mm256_fmadd_ps(_mm256_shuffle_ps(a2,a3,0x88),_mm256_shuffle_ps(a2,a3,0xDD),p23);
    }
    __m128 x=_mm_add_ps(_mm256_castps256_ps128(p01),_mm256_extractf128_ps(p01,1));
    __m128 y=_mm_add_ps(_mm256_castps256_ps128(p23),_mm256_extractf128_ps(p23,1));
    _mm_store_ps(out,_mm_add_ps(_mm_shuffle_ps(x,y,0x88),_mm_shuffle_ps(x,y,0xDD)));
    for(int r=0;r<4;++r) for(int k=56;k<56;k+=2)out[r]+=A[r*128+k]*A[r*128+k+1];
}
static __attribute__((noinline)) void pack_b_and_eta_128(const float *b) {
    const float *bs=b+7168, *bt=b;float *dst=Bp128;
    __m256 lo=_mm256_setzero_ps(),hi=lo;
    for(int t=0;t<14;t++) {
        __builtin_memcpy(dst+0,bs+0,64);
        __builtin_memcpy(dst+16,bs+128,64);
        { __m256 a=_mm256_loadu_ps(bt+0),b=_mm256_loadu_ps(bt+128);
             __m256 c=_mm256_loadu_ps(bt+8),e=_mm256_loadu_ps(bt+136);
             _mm256_store_ps(dst+32,a);_mm256_store_ps(dst+40,c);
             _mm256_store_ps(dst+48,b);_mm256_store_ps(dst+56,e);
             lo=_mm256_fnmadd_ps(a,b,lo); hi=_mm256_fnmadd_ps(c,e,hi); }
        __builtin_memcpy(dst+64,bs+256,64);
        __builtin_memcpy(dst+80,bs+384,64);
        { __m256 a=_mm256_loadu_ps(bt+256),b=_mm256_loadu_ps(bt+384);
             __m256 c=_mm256_loadu_ps(bt+264),e=_mm256_loadu_ps(bt+392);
             _mm256_store_ps(dst+96,a);_mm256_store_ps(dst+104,c);
             _mm256_store_ps(dst+112,b);_mm256_store_ps(dst+120,e);
             lo=_mm256_fnmadd_ps(a,b,lo); hi=_mm256_fnmadd_ps(c,e,hi); }
        __builtin_memcpy(dst+128,bs+512,64);
        bs+=640;bt+=512;dst+=144;
    }
        __builtin_memcpy(dst+0,bs+0,64);
        __builtin_memcpy(dst+16,bs+128,64);
    _mm256_store_ps(neg_eta128,lo);_mm256_store_ps(neg_eta128+8,hi);
}
#endif

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 128) | (N ^ 128) | (K ^ 128)) == 0, 1)) {
        for (int i = 0; i < 128; i += 4) {
            compute_xi_4rows_k56(A + i * 128, xi128 + i);
        }

        #define STD128_K(oa, ob) \
            "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
            "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
            "vbroadcastss " #oa "(%[as]),      %%ymm12\n\t" \
            "vbroadcastss " #oa "+512(%[as]),  %%ymm13\n\t" \
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
            "vbroadcastss " #oa "+1024(%[as]), %%ymm14\n\t" \
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
            "vbroadcastss " #oa "+1536(%[as]), %%ymm15\n\t" \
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

        #define TRK128_PAIR(oa, ob) \
            "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
            "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
            "vmovaps " #ob "+64(%[bp]), %%ymm10\n\t" \
            "vmovaps " #ob "+96(%[bp]), %%ymm11\n\t" \
            TRK128_ROW(   0, oa, "ymm0", "ymm1") \
            TRK128_ROW( 512, oa, "ymm2", "ymm3") \
            TRK128_ROW(1024, oa, "ymm4", "ymm5") \
            TRK128_ROW(1536, oa, "ymm6", "ymm7")

#define BOTH_128(sa,so,pa,po) \
            "vmovaps " #so "(%[bp]),    %%ymm8\n\t" \
            "vmovaps " #so "+32(%[bp]), %%ymm9\n\t" \
            "vbroadcastss " #sa "(%[as]),      %%ymm12\n\t" \
            "vbroadcastss " #sa "+512(%[as]),  %%ymm13\n\t" \
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
            "vbroadcastss " #sa "+1024(%[as]), %%ymm14\n\t" \
            "vmovaps " #po "+64(%[bp]), %%ymm10\n\t" \
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
            "vbroadcastss " #sa "+1536(%[as]), %%ymm15\n\t" \
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
            "vmovaps " #po "+96(%[bp]), %%ymm11\n\t" \
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
            "vmovaps " #po "(%[bp]),    %%ymm8\n\t" \
            "vmovaps " #po "+32(%[bp]), %%ymm9\n\t" \
            TRK128_ROW(   0, pa, "ymm0", "ymm1") \
            TRK128_ROW( 512, pa, "ymm2", "ymm3") \
            TRK128_ROW(1024, pa, "ymm4", "ymm5") \
            TRK128_ROW(1536, pa, "ymm6", "ymm7")


        #pragma GCC unroll 1
        for (int jc = 0; jc < 128; jc += 16) {
            pack_b_and_eta_128(B + jc);
            #pragma GCC unroll 1
            for (int i = 0; i < 128; i += 4) {
                const float *at = A + i * 128;
                const float *as = at + 56;
                const float *bp = Bp128;
                const float *xp = xi128 + i;
                float *cp = C + i * 128 + jc;
                ptrdiff_t gcnt = 14;

                __asm__ __volatile__ (
                    "vmovaps   0(%[ne]), %%ymm8\n\t"
                    "vmovaps  32(%[ne]), %%ymm9\n\t"
                    "vbroadcastss  0(%[xp]), %%ymm12\n\t"
                    "vbroadcastss  4(%[xp]), %%ymm13\n\t"
                    "vsubps %%ymm12, %%ymm8, %%ymm0\n\t"
                    "vbroadcastss  8(%[xp]), %%ymm14\n\t"
                    "vsubps %%ymm12, %%ymm9, %%ymm1\n\t"
                    "vbroadcastss 12(%[xp]), %%ymm15\n\t"
                    "vsubps %%ymm13, %%ymm8, %%ymm2\n\t"
                    "vsubps %%ymm13, %%ymm9, %%ymm3\n\t"
                    "vsubps %%ymm14, %%ymm8, %%ymm4\n\t"
                    "vsubps %%ymm14, %%ymm9, %%ymm5\n\t"
                    "vsubps %%ymm15, %%ymm8, %%ymm6\n\t"
                    "vsubps %%ymm15, %%ymm9, %%ymm7\n\t"

                    ".p2align 5\n\t"
                    "1:\n\t"
                STD128_K(0,0)
                BOTH_128(4,64,0,128)
                STD128_K(8,256)
                BOTH_128(12,320,8,384)
                STD128_K(16,512)
                "addq $16, %[at]\n\t" "addq $20, %[as]\n\t" "addq $576, %[bp]\n\t"
                "decq %[gcnt]\n\t" "jnz 1b\n\t"
                STD128_K(0,0)
                STD128_K(4,64)
                "vmovups %%ymm0,    0(%[cp])\n\t"
                    "vmovups %%ymm1,   32(%[cp])\n\t"
                    "vmovups %%ymm2,  512(%[cp])\n\t"
                    "vmovups %%ymm3,  544(%[cp])\n\t"
                    "vmovups %%ymm4, 1024(%[cp])\n\t"
                    "vmovups %%ymm5, 1056(%[cp])\n\t"
                    "vmovups %%ymm6, 1536(%[cp])\n\t"
                    "vmovups %%ymm7, 1568(%[cp])\n\t"
                    : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [gcnt] "+r"(gcnt)
                    : [cp] "r"(cp), [ne] "r"(neg_eta128), [xp] "r"(xp)
                    : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                      "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
                );
            }
        }
        #undef STD128_K
        #undef TRK128_ROW
        #undef TRK128_PAIR
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
