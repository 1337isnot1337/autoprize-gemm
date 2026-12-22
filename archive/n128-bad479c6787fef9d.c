/* Extends rpinho #155, https://autoprize.org/api/submission?id=155. Davis variant restructures only B packing and negative column-factor reduction. */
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

static inline __attribute__((always_inline)) void compute_xi_4rows_k84(
    const float * restrict A, float * restrict out) {
    __m256 a0 = _mm256_loadu_ps(A +   0), a1 = _mm256_loadu_ps(A + 128);
    __m256 a2 = _mm256_loadu_ps(A + 256), a3 = _mm256_loadu_ps(A + 384);
    __m256 p01 = _mm256_mul_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD));
    __m256 p23 = _mm256_mul_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD));

    for (int k = 8; k < 80; k += 8) {
        a0 = _mm256_loadu_ps(A +   0 + k); a1 = _mm256_loadu_ps(A + 128 + k);
        a2 = _mm256_loadu_ps(A + 256 + k); a3 = _mm256_loadu_ps(A + 384 + k);
        p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD), p01);
        p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD), p23);
    }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));

    /* Pairs (80,81) and (82,83) */
    __m128 t0 = _mm_loadu_ps(A +   0 + 80), t1 = _mm_loadu_ps(A + 128 + 80);
    __m128 t2 = _mm_loadu_ps(A + 256 + 80), t3 = _mm_loadu_ps(A + 384 + 80);
    s01 = _mm_fmadd_ps(_mm_shuffle_ps(t0, t1, 0x88), _mm_shuffle_ps(t0, t1, 0xDD), s01);
    s23 = _mm_fmadd_ps(_mm_shuffle_ps(t2, t3, 0x88), _mm_shuffle_ps(t2, t3, 0xDD), s23);

    __m128 res = _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD));
    _mm_store_ps(out, res);
}

static __attribute__((noinline)) void pack_b_and_eta_128(const float *restrict b) {
    __m256 lo[1]={0},hi[1]={0};
    const float *s=b+10752,*p=b;float *d=Bp128;
    for(int q=0;q<21;q++) {
      { __m256 u=_mm256_loadu_ps(p+0),v=_mm256_loadu_ps(p+128);
          __m256 h=_mm256_loadu_ps(p+8),w=_mm256_loadu_ps(p+136);
          lo[0]=_mm256_fnmadd_ps(u,v,lo[0]);hi[0]=_mm256_fnmadd_ps(h,w,hi[0]);
          _mm256_store_ps(d+16,u);_mm256_store_ps(d+24,h);
          _mm256_store_ps(d+32,v);_mm256_store_ps(d+40,w);
          __builtin_memcpy(d+0,s+0,64);
      }
      { __m256 u=_mm256_loadu_ps(p+256),v=_mm256_loadu_ps(p+384);
          __m256 h=_mm256_loadu_ps(p+264),w=_mm256_loadu_ps(p+392);
          lo[0]=_mm256_fnmadd_ps(u,v,lo[0]);hi[0]=_mm256_fnmadd_ps(h,w,hi[0]);
          _mm256_store_ps(d+64,u);_mm256_store_ps(d+72,h);
          _mm256_store_ps(d+80,v);_mm256_store_ps(d+88,w);
          __builtin_memcpy(d+48,s+128,64);
      }
        p+=512;d+=96;s+=256;
    }
    for(int k=126;k<128;k++) __builtin_memcpy(Bp128+16*k,b+k*128,64);
    _mm256_store_ps(neg_eta128+0,lo[0]);
    _mm256_store_ps(neg_eta128+8,hi[0]);
}

#endif

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 128) | (N ^ 128) | (K ^ 128)) == 0, 1)) {
        for (int i = 0; i < 128; i += 4) {
            compute_xi_4rows_k84(A + i * 128, xi128 + i);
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

        #pragma GCC unroll 1
        for (int jc = 0; jc < 128; jc += 16) {
            pack_b_and_eta_128(B + jc);
            #pragma GCC unroll 1
            for (int i = 0; i < 128; i += 4) {
                const float *at = A + i * 128;
                const float *as = at + 84;
                const float *bp = Bp128;
                const float *xp = xi128 + i;
                float *cp = C + i * 128 + jc;
                ptrdiff_t gcnt = 10;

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
                    STD128_K( 0,   0) TRK128_PAIR( 0,  64)
                    STD128_K( 4, 192) TRK128_PAIR( 8, 256)
                    STD128_K( 8, 384) TRK128_PAIR(16, 448)
                    STD128_K(12, 576) TRK128_PAIR(24, 640)
                    "addq $32,  %[at]\n\t"
                    "addq $16,  %[as]\n\t"
                    "addq $768, %[bp]\n\t"
                    "decq %[gcnt]\n\t"
                    "jnz 1b\n\t"

                    /* Tail: STD 124, TRK (80,81), STD 125, TRK (82,83), STD 126, STD 127 */
                    STD128_K( 0,   0)
                    TRK128_PAIR(0, 64)
                    STD128_K( 4, 192)
                    TRK128_PAIR(8, 256)
                    STD128_K( 8, 384)
                    STD128_K(12, 448)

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
