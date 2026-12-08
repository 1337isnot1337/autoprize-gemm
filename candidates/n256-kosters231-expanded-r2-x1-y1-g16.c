/* Expands selected scalars for one four-row block and reuses the resulting aligned vectors across neighboring 16-column panels. */
/* Adapted from kosters, AutoPrize entry 231: https://autoprize.org/api/submission?id=231
   Preserves the interleaved depth arithmetic; packs adjacent right panels together, blocks the row walk, and stripes pair corrections. */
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
#define W6 0, -1, 0, 0, -1, 0
#define W42 W6, W6, W6, W6, W6, W6, W6
static const int W256[256] __attribute__((aligned(64))) = {
    W42, W42, W42, W42, W42, W42,
    0, -1, 0, 0
};
#undef W42
#undef W6

static float xi_buf[256] __attribute__((aligned(64)));
static float neg_eta_buf[16][16] __attribute__((aligned(64)));
static float bp_panel[16][256*16+16] __attribute__((aligned(64)));

#define STD1_K(ao, bo) \
    "vmovaps " #bo "(%[b]), %%ymm8\n\t" \
    "vmovaps " #bo "+32(%[b]), %%ymm9\n\t" \
    "vmovaps (" #ao ")*16+0(%[ex]), %%ymm12\n\t" \
    "vmovaps (" #ao ")*16+32(%[ex]), %%ymm13\n\t" \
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

#define TRKSLOT0(ao, c0, c1) \
    "vmovaps (" #ao ")*16+0(%[ex]), %%ymm12\n\t" \
    "vmovaps (" #ao ")*16+64(%[ex]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, " c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, " c1 "\n\t"

#define TRKSLOT1(ao, c0, c1) \
    "vmovaps (" #ao ")*16+32(%[ex]), %%ymm12\n\t" \
    "vmovaps (" #ao ")*16+96(%[ex]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, " c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, " c1 "\n\t"

#define TRKSLOT2(ao, c0, c1) \
    "vbroadcastss " #ao "+2048(%[a]), %%ymm12\n\t" \
    "vbroadcastss " #ao "+2052(%[a]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, " c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, " c1 "\n\t"

#define TRKSLOT3(ao, c0, c1) \
    "vbroadcastss " #ao "+3072(%[a]), %%ymm12\n\t" \
    "vbroadcastss " #ao "+3076(%[a]), %%ymm13\n\t" \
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
    TRKSLOT0(ao, "%%ymm0", "%%ymm1") \
    TRKSLOT1(ao, "%%ymm2", "%%ymm3") \
    TRKSLOT2(ao, "%%ymm4", "%%ymm5") \
    TRKSLOT3(ao, "%%ymm6", "%%ymm7")

static inline void compute_xi_256(const float * restrict A) {
    for (int i = 0; i < 256; i += 4) {
        const float *a0 = A + i * 256, *a1 = a0 + 256, *a2 = a0 + 512, *a3 = a0 + 768;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        for (int k = 0; k < 248; k += 8) {
            __m256 w = _mm256_castsi256_ps(_mm256_load_si256((const __m256i *)(W256+k)));
            s0 = _mm256_fmadd_ps(_mm256_and_ps(_mm256_loadu_ps(a0+k),w), _mm256_loadu_ps(a0+k+1), s0);
            s1 = _mm256_fmadd_ps(_mm256_and_ps(_mm256_loadu_ps(a1+k),w), _mm256_loadu_ps(a1+k+1), s1);
            s2 = _mm256_fmadd_ps(_mm256_and_ps(_mm256_loadu_ps(a2+k),w), _mm256_loadu_ps(a2+k+1), s2);
            s3 = _mm256_fmadd_ps(_mm256_and_ps(_mm256_loadu_ps(a3+k),w), _mm256_loadu_ps(a3+k+1), s3);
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

static __attribute__((noinline)) void pack_group(const float *B) {
    for(int p=0;p<16;++p){
        const float *src=B+16*p; float *dst=bp_panel[p];
        __m256 e[4][2]={0};
        for(int k=0;k<84;k+=4) {
            {
                const float *s=src+(k+0)*768; float *d=dst+(k+0)*48;
                __m256 a=_mm256_loadu_ps(s+256),b=_mm256_loadu_ps(s+264),c=_mm256_loadu_ps(s+512),h=_mm256_loadu_ps(s+520);
                __builtin_memcpy(d,s,64); _mm256_store_ps(d+16,a);_mm256_store_ps(d+24,b);_mm256_store_ps(d+32,c);_mm256_store_ps(d+40,h);
                e[0][0]=_mm256_fnmadd_ps(a,c,e[0][0]);e[0][1]=_mm256_fnmadd_ps(b,h,e[0][1]);
            }
            {
                const float *s=src+(k+1)*768; float *d=dst+(k+1)*48;
                __m256 a=_mm256_loadu_ps(s+256),b=_mm256_loadu_ps(s+264),c=_mm256_loadu_ps(s+512),h=_mm256_loadu_ps(s+520);
                __builtin_memcpy(d,s,64); _mm256_store_ps(d+16,a);_mm256_store_ps(d+24,b);_mm256_store_ps(d+32,c);_mm256_store_ps(d+40,h);
                e[1][0]=_mm256_fnmadd_ps(a,c,e[1][0]);e[1][1]=_mm256_fnmadd_ps(b,h,e[1][1]);
            }
            {
                const float *s=src+(k+2)*768; float *d=dst+(k+2)*48;
                __m256 a=_mm256_loadu_ps(s+256),b=_mm256_loadu_ps(s+264),c=_mm256_loadu_ps(s+512),h=_mm256_loadu_ps(s+520);
                __builtin_memcpy(d,s,64); _mm256_store_ps(d+16,a);_mm256_store_ps(d+24,b);_mm256_store_ps(d+32,c);_mm256_store_ps(d+40,h);
                e[2][0]=_mm256_fnmadd_ps(a,c,e[2][0]);e[2][1]=_mm256_fnmadd_ps(b,h,e[2][1]);
            }
            {
                const float *s=src+(k+3)*768; float *d=dst+(k+3)*48;
                __m256 a=_mm256_loadu_ps(s+256),b=_mm256_loadu_ps(s+264),c=_mm256_loadu_ps(s+512),h=_mm256_loadu_ps(s+520);
                __builtin_memcpy(d,s,64); _mm256_store_ps(d+16,a);_mm256_store_ps(d+24,b);_mm256_store_ps(d+32,c);_mm256_store_ps(d+40,h);
                e[3][0]=_mm256_fnmadd_ps(a,c,e[3][0]);e[3][1]=_mm256_fnmadd_ps(b,h,e[3][1]);
            }
        }
            {
                const float *s=src+(84)*768; float *d=dst+(84)*48;
                __m256 a=_mm256_loadu_ps(s+256),b=_mm256_loadu_ps(s+264),c=_mm256_loadu_ps(s+512),h=_mm256_loadu_ps(s+520);
                __builtin_memcpy(d,s,64); _mm256_store_ps(d+16,a);_mm256_store_ps(d+24,b);_mm256_store_ps(d+32,c);_mm256_store_ps(d+40,h);
                e[0][0]=_mm256_fnmadd_ps(a,c,e[0][0]);e[0][1]=_mm256_fnmadd_ps(b,h,e[0][1]);
            }
        __builtin_memcpy(dst+4080,src+255*256,64);
        _mm256_store_ps(neg_eta_buf[p]+0,_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(e[0][0],e[1][0]),e[2][0]),e[3][0]));
        _mm256_store_ps(neg_eta_buf[p]+8,_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(e[0][1],e[1][1]),e[2][1]),e[3][1]));
    }
}
static inline void run_panel_256(const float *expanded,
    const float * restrict A, const float * restrict bp, float * restrict Ccol,
    const float * restrict xi, const float * restrict neg_eta, int start)
{
    #pragma GCC unroll 1
    for (int i=start; i<start+4; i+=4) {
        const float *a = A + i * 256,*ex=expanded;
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
            "addq $384, %[ex]\n\t"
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
            : [ex] "+&r"(ex),[a] "+&r" (a), [b] "+&r" (b), [ng] "+&r" (ng)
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
        _Alignas(64) float expanded[256*2*8];
        for(int j=0;j<256;j+=256){
            pack_group(B+j);
            for(int r=0;r<256;r+=4){
                for(int t=0;t<85;++t) for(int u=0;u<2;++u){
                    _mm256_store_ps(expanded+((3*t+0)*2+u)*8,_mm256_set1_ps(A[(r+u)*256+3*t+0]));
                    _mm256_store_ps(expanded+((3*t+1)*2+u)*8,_mm256_set1_ps(A[(r+u)*256+3*t+1]));
                    _mm256_store_ps(expanded+((3*t+2)*2+u)*8,_mm256_set1_ps(A[(r+u)*256+3*t+2]));
                }
                for(int u=0;u<2;++u)_mm256_store_ps(expanded+(255*2+u)*8,_mm256_set1_ps(A[(r+u)*256+255]));
                for(int p=0;p<16;++p)run_panel_256(expanded,A,bp_panel[p],C+j+16*p,xi_buf,neg_eta_buf[p],r);
            }
        }
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
