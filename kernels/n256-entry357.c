/* Based on kosters' 256 kernel, https://autoprize.org/api/submission?id=231 .
   This version jointly packs neighboring column panels and blocks traversal over rows. */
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

/* 256 = 42 * 6 + 4: in-order [STD(0), TRK(1,2), STD(3), TRK(4,5)] + tail [STD(252), TRK(253,254), STD(255)] */
#define W6 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f
#define W42 W6, W6, W6, W6, W6, W6, W6
static const float W256[256] __attribute__((aligned(64))) = {
    W42, W42, W42, W42, W42, W42,
    0.0f, 1.0f, 0.0f, 0.0f
};
#undef W42
#undef W6

static float xi_buf[256] __attribute__((aligned(64)));
static float neg_eta_buf[2][16] __attribute__((aligned(64)));
static float bp_panel[2][256*16+16] __attribute__((aligned(64)));

#define STD1_K(ao, bo) \
    "vmovaps " #bo "(%[b]), %%ymm8\n\t" \
    "vmovaps " #bo "+32(%[b]), %%ymm9\n\t" \
    "vbroadcastss " #ao "(%[a]), %%ymm12\n\t" \
    "vbroadcastss " #ao "+1024(%[a]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #ao "+2048(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #ao "+3072(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"

#define TRKROW256(ao, c0, c1) \
    "vbroadcastss " #ao "(%[a]), %%ymm12\n\t" \
    "vbroadcastss " #ao "+4(%[a]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, " c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, " c1 "\n\t"

#define TRKPAIR256(ao, bo) \
    "vmovaps " #bo "(%[b]), %%ymm8\n\t" \
    "vmovaps " #bo "+32(%[b]), %%ymm9\n\t" \
    "vmovaps " #bo "+64(%[b]), %%ymm10\n\t" \
    "vmovaps " #bo "+96(%[b]), %%ymm11\n\t" \
    TRKROW256(ao, "%%ymm0", "%%ymm1") \
    TRKROW256(ao + 1024, "%%ymm2", "%%ymm3") \
    TRKROW256(ao + 2048, "%%ymm4", "%%ymm5") \
    TRKROW256(ao + 3072, "%%ymm6", "%%ymm7")

static inline void compute_xi_256(const float * restrict A) {
    for (int i = 0; i < 256; i += 4) {
        const float *a0 = A + i * 256, *a1 = a0 + 256, *a2 = a0 + 512, *a3 = a0 + 768;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        for (int k = 0; k < 248; k += 8) {
            __m256 w = _mm256_load_ps(W256 + k);
            s0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(a0 + k), _mm256_loadu_ps(a0 + k + 1)), w, s0);
            s1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(a1 + k), _mm256_loadu_ps(a1 + k + 1)), w, s1);
            s2 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(a2 + k), _mm256_loadu_ps(a2 + k + 1)), w, s2);
            s3 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(a3 + k), _mm256_loadu_ps(a3 + k + 1)), w, s3);
        }
        __m128 h0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
        __m128 h1 = _mm_add_ps(_mm256_castps256_ps128(s1), _mm256_extractf128_ps(s1, 1));
        __m128 h2 = _mm_add_ps(_mm256_castps256_ps128(s2), _mm256_extractf128_ps(s2, 1));
        __m128 h3 = _mm_add_ps(_mm256_castps256_ps128(s3), _mm256_extractf128_ps(s3, 1));
        __m128 t0 = _mm_unpacklo_ps(h0, h1), t1 = _mm_unpackhi_ps(h0, h1);
        __m128 t2 = _mm_unpacklo_ps(h2, h3), t3 = _mm_unpackhi_ps(h2, h3);
        __m128 r0 = _mm_add_ps(_mm_movelh_ps(t0, t2), _mm_movehl_ps(t2, t0));
        __m128 r1 = _mm_add_ps(_mm_movelh_ps(t1, t3), _mm_movehl_ps(t3, t1));
        __m128 res = _mm_add_ps(r0, r1);
        /* Tail pairs at k=250..251 and k=253..254 */
        __m128 tail = _mm_set_ps(
            a3[250]*a3[251] + a3[253]*a3[254],
            a2[250]*a2[251] + a2[253]*a2[254],
            a1[250]*a1[251] + a1[253]*a1[254],
            a0[250]*a0[251] + a0[253]*a0[254]
        );
        _mm_store_ps(xi_buf + i, _mm_add_ps(res, tail));
    }
}

static inline void run_panel_256(
    const float * restrict A, const float * restrict bp, float * restrict Ccol,
    const float * restrict xi, const float * restrict neg_eta)
{
    #pragma GCC unroll 1
    for (int i = 0; i < 32; i += 4) {
        const float *a = A + i * 256;
        const float *b = bp;
        float *c = Ccol + i * 256;
        const float *xr = xi + i;
        long ng = 42;
        __asm__ __volatile__ (
            "vmovaps   0(%[ne]), %%ymm8\n\t"
            "vmovaps  32(%[ne]), %%ymm9\n\t"
            "vbroadcastss  0(%[xr]), %%ymm12\n\t"
            "vbroadcastss  4(%[xr]), %%ymm13\n\t"
            "vsubps %%ymm12, %%ymm8, %%ymm0\n\t"
            "vsubps %%ymm12, %%ymm9, %%ymm1\n\t"
            "vbroadcastss  8(%[xr]), %%ymm14\n\t"
            "vsubps %%ymm13, %%ymm8, %%ymm2\n\t"
            "vsubps %%ymm13, %%ymm9, %%ymm3\n\t"
            "vbroadcastss 12(%[xr]), %%ymm15\n\t"
            "vsubps %%ymm14, %%ymm8, %%ymm4\n\t"
            "vsubps %%ymm14, %%ymm9, %%ymm5\n\t"
            "vsubps %%ymm15, %%ymm8, %%ymm6\n\t"
            "vsubps %%ymm15, %%ymm9, %%ymm7\n\t"

            ".p2align 5\n\t"
            "1:\n\t"
            STD1_K(0, 0)
            TRKPAIR256(4, 64)
            STD1_K(12, 192)
            TRKPAIR256(16, 256)
            "addq $24, %[a]\n\t"
            "addq $384, %[b]\n\t"
            "decq %[ng]\n\t"
            "jnz 1b\n\t"

            STD1_K(0, 0)
            TRKPAIR256(4, 64)
            STD1_K(12, 192)

            "vmovups %%ymm0,    0(%[c])\n\t"
            "vmovups %%ymm1,   32(%[c])\n\t"
            "vmovups %%ymm2, 1024(%[c])\n\t"
            "vmovups %%ymm3, 1056(%[c])\n\t"
            "vmovups %%ymm4, 2048(%[c])\n\t"
            "vmovups %%ymm5, 2080(%[c])\n\t"
            "vmovups %%ymm6, 3072(%[c])\n\t"
            "vmovups %%ymm7, 3104(%[c])\n\t"
            : [a] "+r" (a), [b] "+r" (b), [ng] "+r" (ng)
            : [c] "r" (c), [xr] "r" (xr), [ne] "r" (neg_eta)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
              "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
              "cc", "memory"
        );
    }
}

#endif

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 256) | (N ^ 256) | (K ^ 256)) == 0, 1)) {
        compute_xi_256(A);
        for (int j=0;j<256;j+=32) {
            __m256 sum[2][2][2]={0};
            for(int k=0;k<256;++k) {
                for(int g=0;g<2;++g) {
                    const float *row=B+k*256+j+16*g;
                    for(int v=0;v<2;++v) {
                        __m256 x=_mm256_loadu_ps(row+8*v);
                        _mm256_store_ps(bp_panel[g]+k*16+8*v,x);
                        if (k%3==2) {
                            __m256 prev=_mm256_loadu_ps(row-256+8*v);
                            int chain=(k/3)&1;
                            sum[g][v][chain]=_mm256_fmadd_ps(x,prev,sum[g][v][chain]);
                        }
                    }
                }
            }
            for(int g=0;g<2;++g) for(int v=0;v<2;++v)
                _mm256_store_ps(neg_eta_buf[g]+8*v,_mm256_sub_ps(_mm256_setzero_ps(),_mm256_add_ps(sum[g][v][0],sum[g][v][1])));
            for(int i=0;i<256;i+=32) for(int g=0;g<2;++g)
                run_panel_256(A+i*256, bp_panel[g], C+i*256+j+g*16, xi_buf+i, neg_eta_buf[g]);
        }
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
