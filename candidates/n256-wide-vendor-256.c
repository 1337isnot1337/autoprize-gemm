/* 1337isnot1337. AVX-512 adaptation of the direct/pair schedule in Davis #385
   (https://autoprize.org/api/submission?id=385, based on rpinho #155).
   Each tile keeps 16 rows by 16 columns in ZMM registers. The AVX2 branch
   retains its upstream attribution below. */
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

    for(int i=0;i<256;++i) {
        const float *a=A+i*256;
        __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0;
        for(int k=0;k<240;k+=24) {
            s0=_mm256_fmadd_ps(_mm256_loadu_ps(a+k),_mm256_loadu_ps(a+k+1),s0);
            s1=_mm256_fmadd_ps(_mm256_loadu_ps(a+k+8),_mm256_loadu_ps(a+k+9),s1);
            s2=_mm256_fmadd_ps(_mm256_loadu_ps(a+k+16),_mm256_loadu_ps(a+k+17),s2);
        }
        s0=_mm256_fmadd_ps(_mm256_loadu_ps(a+240),_mm256_loadu_ps(a+241),s0);
        __m256 last=_mm256_loadu_ps(a+248);
        s1=_mm256_fmadd_ps(last,_mm256_permutevar8x32_ps(last,_mm256_setr_epi32(1,2,3,4,5,6,7,0)),s1);
        /* Phase 0 retains lanes 1,4,7; phase 1 retains 2,5; phase 2 retains 0,3,6. */
        __m256 merged=_mm256_blend_ps(_mm256_blend_ps(s0,s1,0x24),s2,0x49);
        __m128 t=_mm_add_ps(_mm256_castps256_ps128(merged),_mm256_extractf128_ps(merged,1));
        t=_mm_add_ps(t,_mm_movehl_ps(t,t));
        xi_buf[i]=_mm_cvtss_f32(_mm_add_ss(t,_mm_shuffle_ps(t,t,0x55)));
    }

}

static inline void run_panel_256(
    const float * restrict A, const float * restrict bp, float * restrict Ccol,
    const float * restrict xi, const float * restrict neg_eta)
{
    #pragma GCC unroll 1
    for (int i = 0; i < 64; i += 4) {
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
void narrow_gemm(const float * restrict A, const float * restrict B, float * restrict C,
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
            for(int i=0;i<256;i+=64) for(int g=0;g<2;++g)
                run_panel_256(A+i*256, bp_panel[g], C+i*256+j+g*16, xi_buf+i, neg_eta_buf[g]);
        }
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}

#ifdef __AVX512F__
static __attribute__((noinline)) void wide_gemm(const float *restrict a,const float *restrict b,float *restrict c) {
    enum { D=256, R=16, V=1, W=16, P=64 };

    _Alignas(64) float xi[D];
    for(int i=0;i<D;++i) {
        float x=0;
        for(int p=0;p<P;++p) x+=a[i*D+2*p]*a[i*D+2*p+1];
        xi[i]=x;
    }
    for(int col=0;col<D;col+=W) {

        _Alignas(64) __m512 panel[D][V];
        for(int k=0;k<D;++k) for(int v=0;v<V;++v)
            panel[k][v]=_mm512_loadu_ps(b+k*D+col+16*v);

        __m512 eta[V];
        for(int v=0;v<V;++v){
            __m512 e=_mm512_setzero_ps();
            for(int p=0;p<P;++p) e=_mm512_fnmadd_ps(panel[2*p][v],panel[2*p+1][v],e);
            eta[v]=e;
        }
        for(int row=0;row<D;row+=R) {
            __m512 sum[R][V];
            for(int r=0;r<R;++r) for(int v=0;v<V;++v)
                sum[r][v]=_mm512_sub_ps(eta[v],_mm512_set1_ps(xi[row+r]));
            #pragma GCC unroll 2
            for(int t=0;t<64;++t){
            {
                __m512 lo0=panel[2*P+2*t][0];
                #pragma GCC unroll 16
                for(int r=0;r<R;++r){
                    __m512 x=_mm512_set1_ps(a[(row+r)*D+2*P+2*t]);
                    sum[r][0]=_mm512_fmadd_ps(x,lo0,sum[r][0]);
                }
            }
            {
                __m512 lo0=panel[2*P+2*t+1][0];
                #pragma GCC unroll 16
                for(int r=0;r<R;++r){
                    __m512 x=_mm512_set1_ps(a[(row+r)*D+2*P+2*t+1]);
                    sum[r][0]=_mm512_fmadd_ps(x,lo0,sum[r][0]);
                }
            }
            {
                __m512 lo0=panel[2*t][0];
                __m512 hi0=panel[2*t+1][0];
                #pragma GCC unroll 16
                for(int r=0;r<R;++r){
                    __m512 x=_mm512_set1_ps(a[(row+r)*D+2*t]);
                    __m512 y=_mm512_set1_ps(a[(row+r)*D+2*t+1]);
                    sum[r][0]=_mm512_fmadd_ps(_mm512_add_ps(x,hi0),_mm512_add_ps(y,lo0),sum[r][0]);
                }
            }
            }
            for(int r=0;r<R;++r)for(int v=0;v<V;++v)
                _mm512_storeu_ps(c+(row+r)*D+col+16*v,sum[r][v]);
        }
    }
}
static __attribute__((noinline)) void wide_intel(const float *restrict a,const float *restrict b,float *restrict c) {
    enum { D=256, R=8, V=2, W=32, P=64 };

    _Alignas(64) float xi[D];
    for(int i=0;i<D;++i) {
        float x=0;
        for(int p=0;p<P;++p) x+=a[i*D+2*p]*a[i*D+2*p+1];
        xi[i]=x;
    }
    for(int col=0;col<D;col+=W) {

        _Alignas(64) __m512 panel[D][V];
        for(int k=0;k<D;++k) for(int v=0;v<V;++v)
            panel[k][v]=_mm512_loadu_ps(b+k*D+col+16*v);

        __m512 eta[V];
        for(int v=0;v<V;++v){
            __m512 e=_mm512_setzero_ps();
            for(int p=0;p<P;++p) e=_mm512_fnmadd_ps(panel[2*p][v],panel[2*p+1][v],e);
            eta[v]=e;
        }
        for(int row=0;row<D;row+=R) {
            __m512 sum[R][V];
            for(int r=0;r<R;++r) for(int v=0;v<V;++v)
                sum[r][v]=_mm512_sub_ps(eta[v],_mm512_set1_ps(xi[row+r]));
            #pragma GCC unroll 2
            for(int t=0;t<64;++t){
            {
                __m512 lo0=panel[2*P+2*t][0];
                __m512 lo1=panel[2*P+2*t][1];
                #pragma GCC unroll 16
                for(int r=0;r<R;++r){
                    __m512 x=_mm512_set1_ps(a[(row+r)*D+2*P+2*t]);
                    sum[r][0]=_mm512_fmadd_ps(x,lo0,sum[r][0]);
                    sum[r][1]=_mm512_fmadd_ps(x,lo1,sum[r][1]);
                }
            }
            {
                __m512 lo0=panel[2*P+2*t+1][0];
                __m512 lo1=panel[2*P+2*t+1][1];
                #pragma GCC unroll 16
                for(int r=0;r<R;++r){
                    __m512 x=_mm512_set1_ps(a[(row+r)*D+2*P+2*t+1]);
                    sum[r][0]=_mm512_fmadd_ps(x,lo0,sum[r][0]);
                    sum[r][1]=_mm512_fmadd_ps(x,lo1,sum[r][1]);
                }
            }
            {
                __m512 lo0=panel[2*t][0];
                __m512 hi0=panel[2*t+1][0];
                __m512 lo1=panel[2*t][1];
                __m512 hi1=panel[2*t+1][1];
                #pragma GCC unroll 16
                for(int r=0;r<R;++r){
                    __m512 x=_mm512_set1_ps(a[(row+r)*D+2*t]);
                    __m512 y=_mm512_set1_ps(a[(row+r)*D+2*t+1]);
                    sum[r][0]=_mm512_fmadd_ps(_mm512_add_ps(x,hi0),_mm512_add_ps(y,lo0),sum[r][0]);
                    sum[r][1]=_mm512_fmadd_ps(_mm512_add_ps(x,hi1),_mm512_add_ps(y,lo1),sum[r][1]);
                }
            }
            }
            for(int r=0;r<R;++r)for(int v=0;v<V;++v)
                _mm512_storeu_ps(c+(row+r)*D+col+16*v,sum[r][v]);
        }
    }
}
#endif
void challenge_gemm(const float *a,const float *b,float *c,int m,int n,int k){
#ifdef __AVX512F__
    if(__builtin_expect((m==256 && n==256 && k==256),1)) {if(__builtin_cpu_is("intel")) wide_intel(a,b,c); else wide_gemm(a,b,c);return;}
#endif
    narrow_gemm(a,b,c,m,n,k);
}
