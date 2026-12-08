/* 1337isnot1337. AVX-512 adaptation of the direct/pair schedule in Davis #385
   (https://autoprize.org/api/submission?id=385, based on rpinho #155).
   Each tile keeps 8 rows by 32 columns in ZMM registers. The AVX2 branch
   retains its upstream attribution below. */
/* Derived from rpinho, AutoPrize #381 (https://autoprize.org/api/submission?id=381).
 * Expand the original four-row pipeline to exactly cover 32 rows with wider tiles.
 * Two spare vectors accumulate a fifth row. Six-row tiles also recycle a B register
 * pair by loading each successor after the current depth's final multiply. */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((cold,noinline)) void rectangular(const float *a, const float *b, float *c,
                                                       int m, int n, int k) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float s = 0;
            for (int p = 0; p < k; ++p) s += a[(size_t)i*k+p] * b[(size_t)p*n+j];
            c[(size_t)i*n+j] = s;
        }
    }
}

#define TILE5_ODD(K) \
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -128+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vmovups 0+128*" #K "(%[bp]), %%ymm8\n\t"\
        "vmovups 32+128*" #K "(%[bp]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 0+4*" #K "(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 0+4*" #K "(%[ax]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 4+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -124+4*" #K "(%[ap]), %%ymm15\n\t"
#define TILE5_EVEN(K) \
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -128+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vmovups 0+128*" #K "(%[bp]), %%ymm10\n\t"\
        "vmovups 32+128*" #K "(%[bp]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 0+4*" #K "(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 0+4*" #K "(%[ax]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 4+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -124+4*" #K "(%[ap]), %%ymm15\n\t"
static inline __attribute__((always_inline)) void rows5(const float*a,const float*b,float*c) {
    __asm__ volatile(
        "vmovups -128(%[bp]), %%ymm8\n\t"
        "vmovups  -96(%[bp]), %%ymm9\n\t"
        "vbroadcastss    0(%[ap2]), %%ymm14\n\t"
        "vbroadcastss -128(%[ap]),  %%ymm15\n\t"
        "vmulps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vmulps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -128(%[ap2]), %%ymm14\n\t"
        "vmovups    0(%[bp]), %%ymm10\n\t"
        "vmovups   32(%[bp]), %%ymm11\n\t"
        "vmulps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vmulps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss    0(%[ap]),  %%ymm15\n\t"
        "vmulps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vmulps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 0(%[ax]), %%ymm14\n\t"
        "vmulps %%ymm8, %%ymm14, %%ymm12\n\t"
        "vmulps %%ymm9, %%ymm14, %%ymm13\n\t"
        "vbroadcastss    4(%[ap2]), %%ymm14\n\t"
        "vmulps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vmulps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -124(%[ap]),  %%ymm15\n\t"
        TILE5_ODD(1)
        TILE5_EVEN(2)
        TILE5_ODD(3)
        TILE5_EVEN(4)
        TILE5_ODD(5)
        TILE5_EVEN(6)
        TILE5_ODD(7)
        TILE5_EVEN(8)
        TILE5_ODD(9)
        TILE5_EVEN(10)
        TILE5_ODD(11)
        TILE5_EVEN(12)
        TILE5_ODD(13)
        TILE5_EVEN(14)
        TILE5_ODD(15)
        TILE5_EVEN(16)
        TILE5_ODD(17)
        TILE5_EVEN(18)
        TILE5_ODD(19)
        TILE5_EVEN(20)
        TILE5_ODD(21)
        TILE5_EVEN(22)
        TILE5_ODD(23)
        TILE5_EVEN(24)
        TILE5_ODD(25)
        TILE5_EVEN(26)
        TILE5_ODD(27)
        TILE5_EVEN(28)
        TILE5_ODD(29)
        TILE5_EVEN(30)
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -128+124(%[ap2]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
        "vbroadcastss    0+124(%[ap]),  %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 124(%[ax]), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm12\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm13\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vmovups %%ymm6, 384(%[cp])\n\t"
        "vmovups %%ymm7, 416(%[cp])\n\t"
        "vmovups %%ymm12, 512(%[cp])\n\t"
        "vmovups %%ymm13, 544(%[cp])\n\t"
        "vmovups %%ymm0,   0(%[cp])\n\t"
        "vmovups %%ymm1,  32(%[cp])\n\t"
        "vmovups %%ymm4, 256(%[cp])\n\t"
        "vmovups %%ymm5, 288(%[cp])\n\t"
        "vmovups %%ymm2, 128(%[cp])\n\t"
        "vmovups %%ymm3, 160(%[cp])\n\t"
        : : [ap] "r"(a+32), [ap2] "r"(a+96), [ax] "r"(a+128), [bp] "r"(b+32), [cp] "r"(c)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
}
#define TILE6_ODD(K) \
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -128+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 0+4*" #K "(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 0+4*" #K "(%[ax]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 128+4*" #K "(%[ax]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm10\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm11\n\t"\
        "vbroadcastss 4+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vmovups 0+128*" #K "(%[bp]), %%ymm8\n\t"\
        "vmovups 32+128*" #K "(%[bp]), %%ymm9\n\t"\
        "vbroadcastss -124+4*" #K "(%[ap]), %%ymm15\n\t"
#define TILE6_EVEN(K) \
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -128+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 0+4*" #K "(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 0+4*" #K "(%[ax]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 128+4*" #K "(%[ax]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm10\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm11\n\t"\
        "vbroadcastss 4+4*" #K "(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vmovups 0+128*" #K "(%[bp]), %%ymm8\n\t"\
        "vmovups 32+128*" #K "(%[bp]), %%ymm9\n\t"\
        "vbroadcastss -124+4*" #K "(%[ap]), %%ymm15\n\t"
static inline __attribute__((always_inline)) void rows6(const float*a,const float*b,float*c) {
    __asm__ volatile(
        "vmovups -128(%[bp]), %%ymm8\n\t"
        "vmovups -96(%[bp]), %%ymm9\n\t"
        "vbroadcastss    0(%[ap2]), %%ymm14\n\t"
        "vbroadcastss -128(%[ap]),  %%ymm15\n\t"
        "vmulps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vmulps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -128(%[ap2]), %%ymm14\n\t"
        "vmulps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vmulps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss    0(%[ap]),  %%ymm15\n\t"
        "vmulps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vmulps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 0(%[ax]), %%ymm14\n\t"
        "vmulps %%ymm8, %%ymm14, %%ymm12\n\t"
        "vmulps %%ymm9, %%ymm14, %%ymm13\n\t"
        "vbroadcastss 128(%[ax]), %%ymm14\n\t"
        "vmulps %%ymm8, %%ymm14, %%ymm10\n\t"
        "vmulps %%ymm9, %%ymm14, %%ymm11\n\t"
        "vbroadcastss    4(%[ap2]), %%ymm14\n\t"
        "vmulps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vmulps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vmovups 0(%[bp]), %%ymm8\n\t"
        "vmovups 32(%[bp]), %%ymm9\n\t"
        "vbroadcastss -124(%[ap]),  %%ymm15\n\t"
        TILE6_ODD(1)
        TILE6_EVEN(2)
        TILE6_ODD(3)
        TILE6_EVEN(4)
        TILE6_ODD(5)
        TILE6_EVEN(6)
        TILE6_ODD(7)
        TILE6_EVEN(8)
        TILE6_ODD(9)
        TILE6_EVEN(10)
        TILE6_ODD(11)
        TILE6_EVEN(12)
        TILE6_ODD(13)
        TILE6_EVEN(14)
        TILE6_ODD(15)
        TILE6_EVEN(16)
        TILE6_ODD(17)
        TILE6_EVEN(18)
        TILE6_ODD(19)
        TILE6_EVEN(20)
        TILE6_ODD(21)
        TILE6_EVEN(22)
        TILE6_ODD(23)
        TILE6_EVEN(24)
        TILE6_ODD(25)
        TILE6_EVEN(26)
        TILE6_ODD(27)
        TILE6_EVEN(28)
        TILE6_ODD(29)
        TILE6_EVEN(30)
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -128+124(%[ap2]), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss    0+124(%[ap]),  %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 124(%[ax]), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"
        "vbroadcastss 252(%[ax]), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm10\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm11\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vmovups %%ymm6, 384(%[cp])\n\t"
        "vmovups %%ymm7, 416(%[cp])\n\t"
        "vmovups %%ymm12, 512(%[cp])\n\t"
        "vmovups %%ymm13, 544(%[cp])\n\t"
        "vmovups %%ymm10, 640(%[cp])\n\t"
        "vmovups %%ymm11, 672(%[cp])\n\t"
        "vmovups %%ymm0,   0(%[cp])\n\t"
        "vmovups %%ymm1,  32(%[cp])\n\t"
        "vmovups %%ymm4, 256(%[cp])\n\t"
        "vmovups %%ymm5, 288(%[cp])\n\t"
        "vmovups %%ymm2, 128(%[cp])\n\t"
        "vmovups %%ymm3, 160(%[cp])\n\t"
        : : [ap] "r"(a+32), [ap2] "r"(a+96), [ax] "r"(a+128), [bp] "r"(b+32), [cp] "r"(c)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
}
void __attribute__((aligned(64))) narrow_gemm(const float *restrict a,const float *restrict b,float *restrict c,int m,int n,int k) {
    if(__builtin_expect((m^32)|(n^32)|(k^32),0)){rectangular(a,b,c,m,n,k);return;}
    for(int panel=0;panel<32;panel+=16) { int i=0;
        #pragma GCC unroll 1
        for(int group=0;group<4;++group,i+=5) rows5(a+i*32,b+panel,c+i*32+panel);
        #pragma GCC unroll 1
        for(int group=0;group<2;++group,i+=6) rows6(a+i*32,b+panel,c+i*32+panel);
    }
}

#ifdef __AVX512F__
static __attribute__((noinline)) void wide_gemm(const float *restrict a,const float *restrict b,float *restrict c) {
    enum { D=32, R=8, V=2, W=32, P=8 };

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
            for(int t=0;t<8;++t){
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
    if(__builtin_expect((m==32 && n==32 && k==32),1)) {wide_gemm(a,b,c);return;}
#endif
    narrow_gemm(a,b,c,m,n,k);
}
