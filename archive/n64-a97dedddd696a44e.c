/* Cinna Davis. The square fast path pairs separated blocks of the
 * contraction dimension for contiguous coefficient products. Packing and
 * row-correction scratch are per call. The exponent-conditioned path and
 * compensated original-input recovery adapt Davis #674 (whose larger
 * ancestor credits tcb_dna #456 and kosters #472).
 * https://autoprize.org/api/submission?id=674
 * https://autoprize.org/api/submission?id=456
 * https://autoprize.org/api/submission?id=472
 */
/* Davis. Couple k with k+16 for the first 16 depth terms, allowing contiguous SIMD dot products for the shared row and column corrections. */
/* Uses 16 paired depth products and 32 direct outer products, scheduled in a SPSSPS cycle. S denotes a direct multiply. P denotes a Winograd pair. */
/* Extends kosters, AutoPrize #251, https://autoprize.org/api/submission?id=251. Davis version: striped correction reduction and unrolled packed-panel construction, advance-load paired B vectors during ordinary multiply. */
#include <stddef.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>


static inline __attribute__((always_inline)) void compute_xi_4rows_k32(
    const float * restrict A, float * restrict out) {
    __m256 v0=_mm256_mul_ps(_mm256_loadu_ps(A+0),_mm256_loadu_ps(A+16));
    v0=_mm256_fmadd_ps(_mm256_loadu_ps(A+8),_mm256_loadu_ps(A+24),v0);
    __m256 v1=_mm256_mul_ps(_mm256_loadu_ps(A+64),_mm256_loadu_ps(A+80));
    v1=_mm256_fmadd_ps(_mm256_loadu_ps(A+72),_mm256_loadu_ps(A+88),v1);
    __m256 v2=_mm256_mul_ps(_mm256_loadu_ps(A+128),_mm256_loadu_ps(A+144));
    v2=_mm256_fmadd_ps(_mm256_loadu_ps(A+136),_mm256_loadu_ps(A+152),v2);
    __m256 v3=_mm256_mul_ps(_mm256_loadu_ps(A+192),_mm256_loadu_ps(A+208));
    v3=_mm256_fmadd_ps(_mm256_loadu_ps(A+200),_mm256_loadu_ps(A+216),v3);
    __m256 a01=_mm256_hadd_ps(v0,v1),a23=_mm256_hadd_ps(v2,v3);
    __m256 all=_mm256_hadd_ps(a01,a23);
    _mm_store_ps(out,_mm_add_ps(_mm256_castps256_ps128(all),_mm256_extractf128_ps(all,1)));
}
static __attribute__((noinline)) void pack_b_and_eta_64(const float *b, float *Bp64, float *neg_eta64) {
    const float *bs=b+2048, *bt=b;float *dst=Bp64;
    __m256 lo=_mm256_setzero_ps(),hi=lo;
    for(int t=0;t<8;t++) {
        __builtin_memcpy(dst+0,bs+0,64);
        { __m256 a=_mm256_loadu_ps(bt+0),b=_mm256_loadu_ps(bt+1024);
             __m256 c=_mm256_loadu_ps(bt+8),e=_mm256_loadu_ps(bt+1032);
             _mm256_store_ps(dst+16,a);_mm256_store_ps(dst+24,c);
             _mm256_store_ps(dst+32,b);_mm256_store_ps(dst+40,e);
             lo=_mm256_fnmadd_ps(a,b,lo); hi=_mm256_fnmadd_ps(c,e,hi); }
        __builtin_memcpy(dst+48,bs+64,64);
        __builtin_memcpy(dst+64,bs+128,64);
        { __m256 a=_mm256_loadu_ps(bt+64),b=_mm256_loadu_ps(bt+1088);
             __m256 c=_mm256_loadu_ps(bt+72),e=_mm256_loadu_ps(bt+1096);
             _mm256_store_ps(dst+80,a);_mm256_store_ps(dst+88,c);
             _mm256_store_ps(dst+96,b);_mm256_store_ps(dst+104,e);
             lo=_mm256_fnmadd_ps(a,b,lo); hi=_mm256_fnmadd_ps(c,e,hi); }
        __builtin_memcpy(dst+112,bs+192,64);
        bs+=256;bt+=128;dst+=128;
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
    "vbroadcastss " #ro "+" #oa "+64(%[at]), %%ymm13\n\t" \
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
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        for (size_t p = 0; p < (size_t)M*N; ++p) C[p] = 0.0f;
        return;
    }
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
static void span_product(const float * restrict A, const float * restrict B, float * restrict C, int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 64) | (N ^ 64) | (K ^ 64)) == 0, 1)) {
        _Alignas(64) float Bp64[64*16], xi64[64], neg_eta64[16];
        for (int i = 0; i < 64; i += 4) compute_xi_4rows_k32(A + i * 64, xi64 + i);

        #pragma GCC unroll 1
        for (int jc = 0; jc < 64; jc += 16) {
            pack_b_and_eta_64(B + jc, Bp64, neg_eta64);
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
                BOTH_64(8,256,4,320)
                STD64_K(12,448)
                "addq $8, %[at]\n\t" "addq $16, %[as]\n\t" "addq $512, %[bp]\n\t"
                "decq %[gcnt]\n\t" "jnz 1b\n\t"

                "vmovups %%ymm0,   0(%[cp])\n\t" "vmovups %%ymm1,  32(%[cp])\n\t"
                "vmovups %%ymm2, 256(%[cp])\n\t" "vmovups %%ymm3, 288(%[cp])\n\t"
                "vmovups %%ymm4, 512(%[cp])\n\t" "vmovups %%ymm5, 544(%[cp])\n\t"
                "vmovups %%ymm6, 768(%[cp])\n\t" "vmovups %%ymm7, 800(%[cp])\n\t"
                "addq $960, %[at]\n\t" "addq $896, %[as]\n\t" "subq $4096, %[bp]\n\t"
                "addq $16,  %[xp]\n\t" "addq $1024, %[cp]\n\t"
                "decq %[icnt]\n\t" "jnz 2b\n\t"
                : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [xp] "+&r"(xp), [cp] "+&r"(cp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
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

#if defined(__AVX2__) && defined(__FMA__)
enum { DIM=64, COUNT=DIM*DIM };
static _Thread_local _Alignas(64) float balanced_a[COUNT],balanced_b[COUNT];

static inline unsigned max_bits(const float *p){
    __m256i z=_mm256_setzero_si256(),x=z,y=z,w=z,abs=_mm256_set1_epi32(0x7fffffff);
    for(int i=0;i<COUNT;i+=32){
        z=_mm256_max_epu32(z,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i))));
        x=_mm256_max_epu32(x,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i+8))));
        y=_mm256_max_epu32(y,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i+16))));
        w=_mm256_max_epu32(w,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i+24))));
    }
    z=_mm256_max_epu32(_mm256_max_epu32(z,x),_mm256_max_epu32(y,w));
    __m128i v=_mm_max_epu32(_mm256_castsi256_si128(z),_mm256_extracti128_si256(z,1));
    v=_mm_max_epu32(v,_mm_shuffle_epi32(v,0x4e));return (unsigned)_mm_cvtsi128_si32(_mm_max_epu32(v,_mm_shuffle_epi32(v,0xb1)));
}
static inline float as_float(unsigned u){float f;__builtin_memcpy(&f,&u,4);return f;}
static inline float pow2_normal(int e){return as_float((unsigned)(e+127)<<23);}
static __attribute__((noinline)) void scaled_copy(const float *x,float *y,int exponent){
    const int e=exponent>127?127:(exponent < -126?-126:exponent);
    const int rem=exponent-e, f=rem>127?127:(rem < -126?-126:rem);
    __m256 h=_mm256_set1_ps(pow2_normal(e));
    if(!rem){for(int i=0;i<COUNT;i+=8)_mm256_storeu_ps(y+i,_mm256_mul_ps(h,_mm256_loadu_ps(x+i)));return;}
    __m256 l=_mm256_set1_ps(pow2_normal(f)),last=_mm256_set1_ps(pow2_normal(rem-f));
    for(int i=0;i<COUNT;i+=8){__m256 v=_mm256_loadu_ps(x+i);__asm__("vmulps %1,%0,%0" : "+x"(v) : "x"(h));__asm__("vmulps %1,%0,%0" : "+x"(v) : "x"(l));_mm256_storeu_ps(y+i,_mm256_mul_ps(v,last));}
}
static inline int norm_exceeds(const float *c,float threshold){
    __m256 mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)),t=_mm256_set1_ps(threshold);
    for(int i=0;i<COUNT;i+=32){
        __m256 a=_mm256_max_ps(_mm256_and_ps(mask,_mm256_loadu_ps(c+i)),_mm256_and_ps(mask,_mm256_loadu_ps(c+i+8)));
        __m256 b=_mm256_max_ps(_mm256_and_ps(mask,_mm256_loadu_ps(c+i+16)),_mm256_and_ps(mask,_mm256_loadu_ps(c+i+24)));
        if(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_max_ps(a,b),t,_CMP_GT_OQ)))return 1;
    }
    return 0;
}
/* FP32 product residual by FMA and error-free TwoSum. Explicit instructions
   preserve the residual when the caller builds the entire file with fast-math. */
static inline __attribute__((always_inline)) void accurate_step(__m256 a,__m256 b,__m256 *hi,__m256 *lo){
    __m256 p,e,t,b1,err,d,s=*hi,l=*lo;
    __asm__ ("vmulps %[a],%[b],%[p]\n\t" "vmovaps %[p],%[e]\n\t" "vfmsub231ps %[a],%[b],%[e]\n\t"
             "vaddps %[p],%[s],%[t]\n\t" "vsubps %[s],%[t],%[b1]\n\t" "vsubps %[b1],%[t],%[err]\n\t"
             "vsubps %[err],%[s],%[err]\n\t" "vsubps %[b1],%[p],%[d]\n\t" "vaddps %[d],%[err],%[err]\n\t"
             "vaddps %[e],%[err],%[err]\n\t" "vaddps %[err],%[l],%[l]"
             : [p] "=&x"(p),[e] "=&x"(e),[t] "=&x"(t),[b1] "=&x"(b1),[err] "=&x"(err),[d] "=&x"(d),[l] "+&x"(l)
             : [s] "x"(s),[a] "x"(a),[b] "x"(b));
    *hi=t;*lo=l;
}
static __attribute__((noinline)) void accurate_product(const float *a,const float *b,float *c,const int *ids,int nk){
    _Alignas(64) float panel[DIM*16];
    for(int j=0;j<DIM;j+=16){
        for(int k=0;k<nk;++k){_mm256_store_ps(panel+k*16,_mm256_loadu_ps(b+ids[k]*DIM+j));_mm256_store_ps(panel+k*16+8,_mm256_loadu_ps(b+ids[k]*DIM+j+8));}
        for(int i=0;i<DIM;++i){__m256 h0=_mm256_setzero_ps(),l0=h0,h1=h0,l1=h0;
            for(int k=0;k<nk;++k){__m256 x=_mm256_set1_ps(a[i*DIM+ids[k]]);accurate_step(x,_mm256_load_ps(panel+k*16),&h0,&l0);accurate_step(x,_mm256_load_ps(panel+k*16+8),&h1,&l1);}
            _mm256_storeu_ps(c+i*DIM+j,_mm256_add_ps(h0,l0));_mm256_storeu_ps(c+i*DIM+j+8,_mm256_add_ps(h1,l1));
        }
    }
}

/* Repeated TwoSum preserves four successively smaller FP32 components for
   cancellation that would be amplified by a large final exponent restore. */
static inline __attribute__((always_inline)) __m256 two_add(__m256 *acc,__m256 p){
    __m256 t,h,b,e,s=*acc;
    __asm__("vaddps %[p],%[s],%[t]\n\t" "vsubps %[s],%[t],%[b]\n\t" "vsubps %[b],%[t],%[h]\n\t"
            "vsubps %[h],%[s],%[h]\n\t" "vsubps %[b],%[p],%[e]\n\t" "vaddps %[h],%[e],%[e]"
            : [t] "=&x"(t),[h] "=&x"(h),[b] "=&x"(b),[e] "=&x"(e) : [s] "x"(s),[p] "x"(p));*acc=t;return e;
}
static inline __attribute__((always_inline)) void insert_term(__m256 *a,__m256 *b,__m256 *c,__m256 *d,__m256 term){
    term=two_add(a,term);term=two_add(b,term);term=two_add(c,term);*d=_mm256_add_ps(*d,term);
}
static __attribute__((noinline)) void extended_product(const float *a,const float *b,float *c,const int *ids,int nk){
    _Alignas(64) float panel[DIM*8];
    for(int j=0;j<DIM;j+=8){
        for(int k=0;k<nk;++k)_mm256_store_ps(panel+8*k,_mm256_loadu_ps(b+ids[k]*DIM+j));
        for(int i=0;i<DIM;++i){__m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
            for(int k=0;k<nk;++k){__m256 x=_mm256_set1_ps(a[i*DIM+ids[k]]),y=_mm256_load_ps(panel+k*8),p,e;
                __asm__("vmulps %[x],%[y],%[p]\n\t" "vmovaps %[p],%[e]\n\t" "vfmsub231ps %[x],%[y],%[e]"
                        : [p] "=&x"(p),[e] "=&x"(e):[x] "x"(x),[y] "x"(y));
                insert_term(&s0,&s1,&s2,&s3,p);insert_term(&s0,&s1,&s2,&s3,e);
            }
            /* Renormalize from the leading component. Merely adding the tail
               first would lose it when the leading two components cancel. */
            __m256 carry=two_add(&s0,s1);carry=two_add(&s2,carry);s3=_mm256_add_ps(s3,carry);
            carry=two_add(&s0,s2);s3=_mm256_add_ps(s3,carry);
            _mm256_storeu_ps(c+i*DIM+j,_mm256_add_ps(s0,s3));
        }
    }
}
static inline int value_exponent(unsigned u){return u<0x800000u?(31-__builtin_clz(u)-149):((int)(u>>23)-127);}
static inline __m256 mul_stage(__m256 x,__m256 y){__asm__("vmulps %1,%0,%0":"+x"(x):"x"(y));return x;}
/* Determine the true range of matching contraction coordinates before a
   global downscale can discard their products. A zero column or row contributes
   exactly zero; the compensated summation skips it in both operands. */
static __attribute__((noinline)) void recover_original(const float *a,const float *b,float *c){
    _Alignas(64) unsigned am[DIM]={0},bm[DIM];int indices[DIM],ne=0,top=-10000;
    __m256i mask=_mm256_set1_epi32(0x7fffffff);
    for(int row=0;row<DIM;++row){__m256i maxi=_mm256_setzero_si256();
        for(int j=0;j<DIM;j+=8){
            __m256i va=_mm256_and_si256(mask,_mm256_loadu_si256((const __m256i*)(a+row*DIM+j)));
            __m256i vb=_mm256_and_si256(mask,_mm256_loadu_si256((const __m256i*)(b+row*DIM+j)));
            _mm256_store_si256((__m256i*)(am+j),_mm256_max_epu32(va,_mm256_load_si256((const __m256i*)(am+j))));maxi=_mm256_max_epu32(maxi,vb);
        }
        __m128i m=_mm_max_epu32(_mm256_castsi256_si128(maxi),_mm256_extracti128_si256(maxi,1));m=_mm_max_epu32(m,_mm_shuffle_epi32(m,0x4e));m=_mm_max_epu32(m,_mm_shuffle_epi32(m,0xb1));bm[row]=(unsigned)_mm_cvtsi128_si32(m);
    }
    for(int k=0;k<DIM;++k)if(am[k]&&bm[k]){indices[ne++]=k;int e=value_exponent(am[k])+value_exponent(bm[k])+2;top=e>top?e:top;}
    if(!ne){__builtin_memset(c,0,(size_t)COUNT*sizeof(*c));return;}
    int shift=(top>85 || top < -85)?top:0;
    if(shift){
        _Alignas(64) float alpha[3][DIM],beta[3][DIM];
        for(int k=0;k<DIM;++k){
            if(!am[k]||!bm[k]){for(int z=0;z<3;++z)alpha[z][k]=beta[z][k]=0;continue;}
            int x=(value_exponent(bm[k])-value_exponent(am[k])-shift)/2,y=-shift-x;
            for(int z=0;z<3;++z){int u=x>127?127:x< -126?-126:x,v=y>127?127:y< -126?-126:y;alpha[z][k]=pow2_normal(u);beta[z][k]=pow2_normal(v);x-=u;y-=v;}
        }
        for(int k=0;k<DIM;++k){__m256 y0=_mm256_set1_ps(beta[0][k]),y1=_mm256_set1_ps(beta[1][k]),y2=_mm256_set1_ps(beta[2][k]);
            for(int j=0;j<DIM;j+=8){__m256 x=_mm256_loadu_ps(a+k*DIM+j),y=_mm256_loadu_ps(b+k*DIM+j);
                x=mul_stage(x,_mm256_load_ps(alpha[0]+j));x=mul_stage(x,_mm256_load_ps(alpha[1]+j));x=mul_stage(x,_mm256_load_ps(alpha[2]+j));
                y=mul_stage(y,y0);y=mul_stage(y,y1);y=mul_stage(y,y2);
                _mm256_store_ps(balanced_a+k*DIM+j,x);_mm256_store_ps(balanced_b+k*DIM+j,y);
            }
        }
        a=balanced_a;b=balanced_b;
    }
    accurate_product(a,b,c,indices,ne);
    if(shift>45 && !norm_exceeds(c,0x1p-14f))extended_product(a,b,c,indices,ne);
    if(shift)scaled_copy(c,c,shift);
}
static void guarded_product(const float *a,const float *b,float *c){
    const float *source_a=a,*source_b=b;
    unsigned u=max_bits(a),v=max_bits(b);
    if(u>=0x7f800000u || v>=0x7f800000u){gemm_fallback(a,b,c,DIM,DIM,DIM);return;}
    if(u==0 || v==0){__builtin_memset(c,0,(size_t)COUNT*sizeof(*c));return;}
    int ea=u<0x800000u?(31-__builtin_clz(u)-149):((int)(u>>23)-127);
    int eb=v<0x800000u?(31-__builtin_clz(v)-149):((int)(v>>23)-127),sa=0,sb=0;
    /* Keeping normalized operands near unity also prevents overflow in the
       quadratic row/column correction terms when both inputs are large. */
    unsigned before=_mm_getcsr();int gradual=(ea < -80 || eb < -80 || ea > 80 || eb > 80);
    if(gradual)_mm_setcsr(before & ~0x8040u);
    if(ea < -40 || eb < -40 || ea > 40 || eb > 40){sa=-ea;sb=-eb;}
    else if(ea-eb>1 || eb-ea>1){sa=(eb-ea)/2;sb=-sa;}
    if(sa){scaled_copy(a,balanced_a,sa);a=balanced_a;}
    if(sb){scaled_copy(b,balanced_b,sb);b=balanced_b;}
    float am=pow2_normal(ea+sa+1),bm=pow2_normal(eb+sb+1);
    span_product(a,b,c,64,64,64);
    /* n*max|A|*max|B| is an upper bound on every absolute dot sum. A small
       output on this scale indicates cancellation or little overlapping support.
       This is a conditioning screen, not a universal forward-error bound. */
    if(!norm_exceeds(c,(am*bm)*(DIM*(1.0f/64.0f))))recover_original(source_a,source_b,c);
    else if(sa+sb)scaled_copy(c,c,-sa-sb);
    if(gradual)_mm_setcsr((_mm_getcsr()&0x3fu)|(before&~0x3fu));
}
#endif

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 64) | (N ^ 64) | (K ^ 64)) == 0, 1)) {
        guarded_product(A,B,C);
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
