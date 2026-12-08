/* 1337isnot1337. AVX-512 adaptation of the direct/pair schedule in Davis #385
   (https://autoprize.org/api/submission?id=385, based on rpinho #155).
   Each tile keeps 16 rows by 16 columns in ZMM registers. The AVX2 branch
   retains its upstream attribution below. */
/* Uses 16 paired depth products and 32 direct outer products, scheduled in a SPSSPS cycle. S denotes a direct multiply. P denotes a Winograd pair. */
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
    const float *bs=b+2048, *bt=b;float *dst=Bp64;
    __m256 lo=_mm256_setzero_ps(),hi=lo;
    for(int t=0;t<8;t++) {
        __builtin_memcpy(dst+0,bs+0,64);
        { __m256 a=_mm256_loadu_ps(bt+0),b=_mm256_loadu_ps(bt+64);
             __m256 c=_mm256_loadu_ps(bt+8),e=_mm256_loadu_ps(bt+72);
             _mm256_store_ps(dst+16,a);_mm256_store_ps(dst+24,c);
             _mm256_store_ps(dst+32,b);_mm256_store_ps(dst+40,e);
             lo=_mm256_fnmadd_ps(a,b,lo); hi=_mm256_fnmadd_ps(c,e,hi); }
        __builtin_memcpy(dst+48,bs+64,64);
        __builtin_memcpy(dst+64,bs+128,64);
        { __m256 a=_mm256_loadu_ps(bt+128),b=_mm256_loadu_ps(bt+192);
             __m256 c=_mm256_loadu_ps(bt+136),e=_mm256_loadu_ps(bt+200);
             _mm256_store_ps(dst+80,a);_mm256_store_ps(dst+88,c);
             _mm256_store_ps(dst+96,b);_mm256_store_ps(dst+104,e);
             lo=_mm256_fnmadd_ps(a,b,lo); hi=_mm256_fnmadd_ps(c,e,hi); }
        __builtin_memcpy(dst+112,bs+192,64);
        bs+=256;bt+=256;dst+=128;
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
    "vbroadcastss " #ro "+" #oa "+4(%[at]), %%ymm13\n\t" \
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
void narrow_gemm(const float * restrict A, const float * restrict B, float * restrict C, int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 64) | (N ^ 64) | (K ^ 64)) == 0, 1)) {
        for (int i = 0; i < 64; i += 4) compute_xi_4rows_k32(A + i * 64, xi64 + i);

        #pragma GCC unroll 1
        for (int jc = 0; jc < 64; jc += 16) {
            pack_b_and_eta_64(B + jc);
            const float *at = A, *as = A + 32, *bp = Bp64, *xp = xi64;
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
                "movq $8, %[gcnt]\n\t"
                ".p2align 5\n\t" "1:\n\t"
                BOTH_64(0,0,0,64)
                STD64_K(4,192)
                BOTH_64(8,256,8,320)
                STD64_K(12,448)
                "addq $16, %[at]\n\t" "addq $16, %[as]\n\t" "addq $512, %[bp]\n\t"
                "decq %[gcnt]\n\t" "jnz 1b\n\t"

                "vmovups %%ymm0,   0(%[cp])\n\t" "vmovups %%ymm1,  32(%[cp])\n\t"
                "vmovups %%ymm2, 256(%[cp])\n\t" "vmovups %%ymm3, 288(%[cp])\n\t"
                "vmovups %%ymm4, 512(%[cp])\n\t" "vmovups %%ymm5, 544(%[cp])\n\t"
                "vmovups %%ymm6, 768(%[cp])\n\t" "vmovups %%ymm7, 800(%[cp])\n\t"
                "addq $896, %[at]\n\t" "addq $896, %[as]\n\t" "subq $4096, %[bp]\n\t"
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

#ifdef __AVX512F__
static __attribute__((noinline)) void wide_gemm(const float *restrict a,const float *restrict b,float *restrict c) {
    enum { D=64, R=16, V=1, W=16, P=16 };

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
            for(int t=0;t<16;++t){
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
    enum { D=64, R=8, V=2, W=32, P=0 };
    for(int col=0;col<D;col+=W) {

        _Alignas(64) __m512 panel[D][V];
        for(int k=0;k<D;++k) for(int v=0;v<V;++v)
            panel[k][v]=_mm512_loadu_ps(b+k*D+col+16*v);
        for(int row=0;row<D;row+=R) {
            __m512 sum[R][V];
            for(int r=0;r<R;++r) for(int v=0;v<V;++v)
                sum[r][v]=_mm512_setzero_ps();
            #pragma GCC unroll 4
            for(int k=0;k<D;++k){
            {
                __m512 lo0=panel[k][0];
                __m512 lo1=panel[k][1];
                #pragma GCC unroll 16
                for(int r=0;r<R;++r){
                    __m512 x=_mm512_set1_ps(a[(row+r)*D+k]);
                    sum[r][0]=_mm512_fmadd_ps(x,lo0,sum[r][0]);
                    sum[r][1]=_mm512_fmadd_ps(x,lo1,sum[r][1]);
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
    if(__builtin_expect((m==64 && n==64 && k==64),1)) {if(__builtin_cpu_is("intel")) wide_intel(a,b,c); else wide_gemm(a,b,c);return;}
#endif
    narrow_gemm(a,b,c,m,n,k);
}
