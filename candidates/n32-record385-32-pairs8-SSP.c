/* Derives the mixed operation scheduling from our AutoPrize #385:
   https://autoprize.org/api/submission?id=385, adapted from rpinho #155
   (https://autoprize.org/api/submission?id=155). Read both rows of each pair
   directly from the caller's B and fully specialize the finite depth sequence. */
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
#define STD128_K(oa, ob) \
            "vmovups " #ob "(%[bp]),    %%ymm8\n\t" \
            "vmovups " #ob "+32(%[bp]), %%ymm9\n\t" \
            "vbroadcastss " #oa "(%[as]),      %%ymm12\n\t" \
            "vbroadcastss " #oa "+128(%[as]),  %%ymm13\n\t" \
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
            "vbroadcastss " #oa "+256(%[as]), %%ymm14\n\t" \
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
            "vbroadcastss " #oa "+384(%[as]), %%ymm15\n\t" \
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
            "vmovups " #ob "(%[bp]),    %%ymm8\n\t" \
            "vmovups " #ob "+32(%[bp]), %%ymm9\n\t" \
            "vmovups " #ob "+128(%[bp]), %%ymm10\n\t" \
            "vmovups " #ob "+160(%[bp]), %%ymm11\n\t" \
            TRK128_ROW(   0, oa, "ymm0", "ymm1") \
            TRK128_ROW( 128, oa, "ymm2", "ymm3") \
            TRK128_ROW(256, oa, "ymm4", "ymm5") \
            TRK128_ROW(384, oa, "ymm6", "ymm7")

#define BOTH_128(sa,so,pa,po) \
            "vmovups " #so "(%[bp]),    %%ymm8\n\t" \
            "vmovups " #so "+32(%[bp]), %%ymm9\n\t" \
            "vbroadcastss " #sa "(%[as]),      %%ymm12\n\t" \
            "vbroadcastss " #sa "+128(%[as]),  %%ymm13\n\t" \
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
            "vbroadcastss " #sa "+256(%[as]), %%ymm14\n\t" \
            "vmovups " #po "+128(%[bp]), %%ymm10\n\t" \
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
            "vbroadcastss " #sa "+384(%[as]), %%ymm15\n\t" \
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
            "vmovups " #po "+160(%[bp]), %%ymm11\n\t" \
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
            "vmovups " #po "(%[bp]),    %%ymm8\n\t" \
            "vmovups " #po "+32(%[bp]), %%ymm9\n\t" \
            TRK128_ROW(   0, pa, "ymm0", "ymm1") \
            TRK128_ROW( 128, pa, "ymm2", "ymm3") \
            TRK128_ROW(256, pa, "ymm4", "ymm5") \
            TRK128_ROW(384, pa, "ymm6", "ymm7")


        
void __attribute__((aligned(64))) challenge_gemm(const float *restrict a,const float *restrict b,float *restrict c,int m,int n,int k) {
    enum { d=32, pairs=8 };
    if(__builtin_expect((m^d)|(n^d)|(k^d),0)) {rectangular(a,b,c,m,n,k);return;}
    _Alignas(32) float rb[d];
    for(int i=0;i<d;i+=4) {
        const float *ptr=a+i*d;
        __m256 x=_mm256_setzero_ps(),y=x;
        for(int t=0;t<2*(pairs/4*4);t+=8) {
            __m256 a0=_mm256_loadu_ps(ptr+t),a1=_mm256_loadu_ps(ptr+d+t);
            __m256 a2=_mm256_loadu_ps(ptr+2*d+t),a3=_mm256_loadu_ps(ptr+3*d+t);
            x=_mm256_fmadd_ps(_mm256_shuffle_ps(a0,a1,0x88),_mm256_shuffle_ps(a0,a1,0xdd),x);
            y=_mm256_fmadd_ps(_mm256_shuffle_ps(a2,a3,0x88),_mm256_shuffle_ps(a2,a3,0xdd),y);
        }
        __m128 xl=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
        __m128 yl=_mm_add_ps(_mm256_castps256_ps128(y),_mm256_extractf128_ps(y,1));
        _mm_store_ps(rb+i,_mm_add_ps(_mm_shuffle_ps(xl,yl,0x88),_mm_shuffle_ps(xl,yl,0xdd)));
        for(int r=0;r<4;r++) for(int t=pairs/4*4;t<pairs;t++)
            rb[i+r]+=ptr[r*d+2*t]*ptr[r*d+2*t+1];
    }
    for(int j=0;j<d;j+=16) {
        _Alignas(64) __m256 eta[2];
        for(int v=0;v<2;++v) {
            __m256 e=_mm256_setzero_ps();
            for(int t=0;t<pairs;++t) e=_mm256_fnmadd_ps(_mm256_loadu_ps(b+2*t*d+j+v*8),_mm256_loadu_ps(b+(2*t+1)*d+j+v*8),e);
            eta[v]=e;
        }
        for(int i=0;i<d;i+=4) {
            __asm__ volatile(
            "vmovups (%[eta]), %%ymm8\n\t"
            "vmovups 32(%[eta]), %%ymm9\n\t"
            "vbroadcastss 0(%[bias]), %%ymm12\n\t"
            "vsubps %%ymm12, %%ymm8, %%ymm0\n\t"
            "vsubps %%ymm12, %%ymm9, %%ymm1\n\t"
            "vbroadcastss 4(%[bias]), %%ymm12\n\t"
            "vsubps %%ymm12, %%ymm8, %%ymm2\n\t"
            "vsubps %%ymm12, %%ymm9, %%ymm3\n\t"
            "vbroadcastss 8(%[bias]), %%ymm12\n\t"
            "vsubps %%ymm12, %%ymm8, %%ymm4\n\t"
            "vsubps %%ymm12, %%ymm9, %%ymm5\n\t"
            "vbroadcastss 12(%[bias]), %%ymm12\n\t"
            "vsubps %%ymm12, %%ymm8, %%ymm6\n\t"
            "vsubps %%ymm12, %%ymm9, %%ymm7\n\t"
            STD128_K(64,2048)
BOTH_128(68,2176,0,0)
STD128_K(72,2304)
BOTH_128(76,2432,8,256)
STD128_K(80,2560)
BOTH_128(84,2688,16,512)
STD128_K(88,2816)
BOTH_128(92,2944,24,768)
STD128_K(96,3072)
BOTH_128(100,3200,32,1024)
STD128_K(104,3328)
BOTH_128(108,3456,40,1280)
STD128_K(112,3584)
BOTH_128(116,3712,48,1536)
STD128_K(120,3840)
BOTH_128(124,3968,56,1792)
            "vmovups %%ymm0, 0(%[c])\n\t"
            "vmovups %%ymm1, 32(%[c])\n\t"
            "vmovups %%ymm2, 128(%[c])\n\t"
            "vmovups %%ymm3, 160(%[c])\n\t"
            "vmovups %%ymm4, 256(%[c])\n\t"
            "vmovups %%ymm5, 288(%[c])\n\t"
            "vmovups %%ymm6, 384(%[c])\n\t"
            "vmovups %%ymm7, 416(%[c])\n\t"
            :
            : [eta] "r"(eta),[bias] "r"(rb+i),[at] "r"(a+i*d),[as] "r"(a+i*d),[bp] "r"(b+j),[c] "r"(c+i*d+j)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15","memory");
        }
    }
}
