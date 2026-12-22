/* Adapted from kosters, AutoPrize entry 231: https://autoprize.org/api/submission?id=231
   FP32 GEMM with contiguous depth bands for paired operands and vector dot-product corrections. */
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

static float xi_buf[256] __attribute__((aligned(64)));
static float neg_eta_buf[16] __attribute__((aligned(64)));
static float bp_panel[256 * 16] __attribute__((aligned(64)));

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
    "vbroadcastss " #ao "+256(%[a]), %%ymm13\n\t" \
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


static inline float sum8(__m256 x) {
    __m128 a=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    a=_mm_add_ps(a,_mm_movehl_ps(a,a));
    return _mm_cvtss_f32(_mm_add_ss(a,_mm_shuffle_ps(a,a,0x55)));
}
static inline void compute_xi_256(const float *a) {
    for(int i=0;i<256;++i) {
        const float *x=a+i*256+128, *y=x+64;
        __m256 e=_mm256_setzero_ps(),f=e;
        int k=0;
        for(;k+16<=64;k+=16) {
            e=_mm256_fmadd_ps(_mm256_loadu_ps(x+k),_mm256_loadu_ps(y+k),e);
            f=_mm256_fmadd_ps(_mm256_loadu_ps(x+k+8),_mm256_loadu_ps(y+k+8),f);
        }
        float total=sum8(_mm256_add_ps(e,f));
        for(;k<64;++k) total+=x[k]*y[k];
        xi_buf[i]=total;
    }
}
static __attribute__((noinline)) void pack_b_and_eta_256(const float *b,float *dst,float *eta) {
    __m256 x=_mm256_setzero_ps(),y=x;
    for(int t=0;t<64;++t) {
        const float *s=b+t*256,*lo=s+32768,*hi=lo+16384;
        __m256 l=_mm256_loadu_ps(lo),l8=_mm256_loadu_ps(lo+8);
        __m256 h=_mm256_loadu_ps(hi),h8=_mm256_loadu_ps(hi+8);
        _mm256_store_ps(dst,_mm256_loadu_ps(s));_mm256_store_ps(dst+8,_mm256_loadu_ps(s+8));
        _mm256_store_ps(dst+16,l); _mm256_store_ps(dst+24,l8);
        _mm256_store_ps(dst+32,h); _mm256_store_ps(dst+40,h8);
        x=_mm256_fmadd_ps(l,h,x); y=_mm256_fmadd_ps(l8,h8,y); dst+=48;
    }
    for(int t=64;t<128;++t,dst+=16) __builtin_memcpy(dst,b+t*256,64);
    _mm256_store_ps(eta,_mm256_sub_ps(_mm256_setzero_ps(),x));
    _mm256_store_ps(eta+8,_mm256_sub_ps(_mm256_setzero_ps(),y));
}
static inline void run_panel_256(
    const float * restrict A, const float * restrict bp, float * restrict Ccol,
    const float * restrict xi, const float * restrict neg_eta)
{
    #pragma GCC unroll 1
    for (int i = 0; i < 256; i += 4) {
        const float *a = A + i * 256;
        const float *b = bp;
        float *c = Ccol + i * 256;
        const float *xr = xi + i;
        long ng = 16;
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
            TRKPAIR256(512, 64)
            STD1_K(4, 192)
            TRKPAIR256(516, 256)
            STD1_K(8, 384)
            TRKPAIR256(520, 448)
            STD1_K(12, 576)
            TRKPAIR256(524, 640)
            "addq $16, %[a]\n\t"
            "addq $768, %[b]\n\t"
            "decq %[ng]\n\t"
            "jnz 1b\n\t"
            STD1_K(0, 0)
            STD1_K(4, 64)
            STD1_K(8, 128)
            STD1_K(12, 192)
            STD1_K(16, 256)
            STD1_K(20, 320)
            STD1_K(24, 384)
            STD1_K(28, 448)
            STD1_K(32, 512)
            STD1_K(36, 576)
            STD1_K(40, 640)
            STD1_K(44, 704)
            STD1_K(48, 768)
            STD1_K(52, 832)
            STD1_K(56, 896)
            STD1_K(60, 960)
            STD1_K(64, 1024)
            STD1_K(68, 1088)
            STD1_K(72, 1152)
            STD1_K(76, 1216)
            STD1_K(80, 1280)
            STD1_K(84, 1344)
            STD1_K(88, 1408)
            STD1_K(92, 1472)
            STD1_K(96, 1536)
            STD1_K(100, 1600)
            STD1_K(104, 1664)
            STD1_K(108, 1728)
            STD1_K(112, 1792)
            STD1_K(116, 1856)
            STD1_K(120, 1920)
            STD1_K(124, 1984)
            STD1_K(128, 2048)
            STD1_K(132, 2112)
            STD1_K(136, 2176)
            STD1_K(140, 2240)
            STD1_K(144, 2304)
            STD1_K(148, 2368)
            STD1_K(152, 2432)
            STD1_K(156, 2496)
            STD1_K(160, 2560)
            STD1_K(164, 2624)
            STD1_K(168, 2688)
            STD1_K(172, 2752)
            STD1_K(176, 2816)
            STD1_K(180, 2880)
            STD1_K(184, 2944)
            STD1_K(188, 3008)
            STD1_K(192, 3072)
            STD1_K(196, 3136)
            STD1_K(200, 3200)
            STD1_K(204, 3264)
            STD1_K(208, 3328)
            STD1_K(212, 3392)
            STD1_K(216, 3456)
            STD1_K(220, 3520)
            STD1_K(224, 3584)
            STD1_K(228, 3648)
            STD1_K(232, 3712)
            STD1_K(236, 3776)
            STD1_K(240, 3840)
            STD1_K(244, 3904)
            STD1_K(248, 3968)
            STD1_K(252, 4032)
            "vmovups %%ymm0,    0(%[c])\n\t"
            "vmovups %%ymm1,   32(%[c])\n\t"
            "vmovups %%ymm2, 1024(%[c])\n\t"
            "vmovups %%ymm3, 1056(%[c])\n\t"
            "vmovups %%ymm4, 2048(%[c])\n\t"
            "vmovups %%ymm5, 2080(%[c])\n\t"
            "vmovups %%ymm6, 3072(%[c])\n\t"
            "vmovups %%ymm7, 3104(%[c])\n\t"
            : [a] "+&r" (a), [b] "+&r" (b), [ng] "+&r" (ng)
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
        for (int j = 0; j < 256; j += 16) {
            pack_b_and_eta_256(B + j, bp_panel, neg_eta_buf);
            run_panel_256(A, bp_panel, C + j, xi_buf, neg_eta_buf);
        }
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
