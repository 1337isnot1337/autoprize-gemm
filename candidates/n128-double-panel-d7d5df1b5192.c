/* guillochon: prefetch the next 16-column B panel (4 rows per 4-row block) during the current panel, so the 512-byte-strided pack reads hit L1.
   Kernel otherwise from 1337isnot1337 #385 (https://autoprize.org/api/submission?id=385), itself from rpinho #155. */
/* Uses 28 paired depth products and 72 direct outer products, scheduled in a SSPSSPS cycle. S denotes a direct multiply. P denotes a Winograd pair. */
/* Extends rpinho, AutoPrize #155, https://autoprize.org/api/submission?id=155. Davis version: striped correction reduction and unrolled packed-panel construction, advance-load paired B vectors during ordinary multiply. */
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

/* Cinna Davis: 16-column panels share blocked A traversal and carry a fused forward bound. guillochon #693: https://autoprize.org/api/submission?id=693 */
/* Each finite binary32 product is an integer multiple of 2^-298. Accumulate signed base-2^32 limbs and round the final magnitude once to binary32. */
static float exact_dot(const float*a,const float*b,int kmax,size_t stride){
    int64_t limb[19]={0};uint32_t w[19];
    for(int k=0;k<kmax;++k){
        uint32_t x,y;__builtin_memcpy(&x,a+k,4);__builtin_memcpy(&y,b+stride*k,4);
        unsigned ex=(x>>23)&255u,ey=(y>>23)&255u;
        if(ex==255||ey==255){double sum=0;for(int t=0;t<kmax;++t)sum+=(double)a[t]*(double)b[stride*t];return (float)sum;}
        uint32_t mx=(x&0x7fffffu)|(ex?0x800000u:0u),my=(y&0x7fffffu)|(ey?0x800000u:0u);
        unsigned shift=(ex?ex-1:0)+(ey?ey-1:0),j=shift/32;
        __uint128_t term=(__uint128_t)((uint64_t)mx*my)<<(shift%32);
        int64_t sign=(x^y)>>31?-1:1;
        limb[j]+=sign*(int64_t)(uint32_t)term;
        limb[j+1]+=sign*(int64_t)(uint32_t)(term>>32);
        limb[j+2]+=sign*(int64_t)(uint32_t)(term>>64);
    }
    for(int j=0;j<18;++j){w[j]=(uint32_t)limb[j];limb[j+1]+=(limb[j]-(int64_t)w[j])/4294967296LL;}
    w[18]=(uint32_t)limb[18];int negative=limb[18]<0;
    if(negative){uint64_t carry=1;for(int j=0;j<19;++j){uint64_t v=(uint64_t)(uint32_t)~w[j]+carry;w[j]=(uint32_t)v;carry=v>>32;}}
    int j=18;while(j>=0&&!w[j])--j;if(j<0)return 0;
    int top=32*j+31-__builtin_clz(w[j]);
    unsigned drop=top<172?149u:(unsigned)(top-23);unsigned idx=drop/32,bit=drop%32;
    uint64_t bits=(uint64_t)w[idx]|((uint64_t)w[idx+1]<<32);
    uint32_t q=(uint32_t)(bits>>bit),half_at=drop-1,half_ix=half_at/32,half_bit=half_at%32;
    uint32_t half=(w[half_ix]>>half_bit)&1u;
    uint32_t sticky=w[half_ix]&((1u<<half_bit)-1u);
    for(unsigned i=0;i<half_ix;++i)sticky|=w[i];
    if(half&&(sticky||(q&1u)))++q;
    uint32_t result;
    if(top<172)result=q;
    else{unsigned exponent=(unsigned)(top-171);if(q==0x1000000u){q>>=1;++exponent;}
        result=exponent>=255?0x7f800000u:((exponent<<23)|(q&0x7fffffu));}
    result|=(uint32_t)negative<<31;float answer;__builtin_memcpy(&answer,&result,4);return answer;
}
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

/* One sufficiently large component lower bounds the norm of the complete output. */
static inline int norm_at_least(const float *c, int length, float threshold){
    const __m256 t=_mm256_set1_ps(threshold),mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for(int i=0;i<length;i+=32){
        __m256 m=_mm256_max_ps(_mm256_max_ps(_mm256_and_ps(mask,_mm256_loadu_ps(c+i)),_mm256_and_ps(mask,_mm256_loadu_ps(c+i+8))),
                               _mm256_max_ps(_mm256_and_ps(mask,_mm256_loadu_ps(c+i+16)),_mm256_and_ps(mask,_mm256_loadu_ps(c+i+24))));
        if(_mm256_movemask_ps(_mm256_cmp_ps(m,t,_CMP_GE_OQ)))return 1;
    }
    return 0;
}
static void exact_gemm(const float*a,const float*b,float*c,int m,int n,int k){
      for(int i=0;i<m;i++)for(int j=0;j<n;j++)c[(size_t)i*n+j]=exact_dot(a+(size_t)i*k,b+j,k,n);}
/* Called only after both FP32 certificates fail and the input-energy cap holds.
 * Each FP32 product is exact in binary64. Measure its dot-specific absolute
 * term sum and the final conversion error, then repair difficult dots in limbs. */
static __attribute__((noinline,cold)) void repair128(const float*a,const float*b,float*c){
    for(int i=0;i<128;i++)for(int j=0;j<128;j++){
        double sum=0,mag=0;
        for(int k=0;k<128;k++){
            double z=(double)a[128*i+k]*(double)b[128*k+j];sum+=z;mag+=__builtin_fabs(z);
        }
        float q=(float)sum;
        double err=__builtin_fabs((double)q-sum)+0x1p-53*256.0*mag+1e-15;
        double ab=__builtin_fabs((double)q);
        c[128*i+j]=err<=(ab>1?ab:1)*0x1p-14*0.9999?q:exact_dot(a+128*i,b+j,128,128);
    }
}
static inline float max4norm(__m256 a,__m256 b,__m256 c,__m256 d){
    __m256 t=_mm256_hadd_ps(_mm256_hadd_ps(a,b),_mm256_hadd_ps(c,d));__m128 q=_mm_add_ps(_mm256_castps256_ps128(t),_mm256_extractf128_ps(t,1));
    q=_mm_max_ps(q,_mm_shuffle_ps(q,q,0x4e));return _mm_cvtss_f32(_mm_max_ps(q,_mm_shuffle_ps(q,q,0xb1)));}
static inline float vmax(__m256 x){__m128 v=_mm_max_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    v=_mm_max_ps(v,_mm_shuffle_ps(v,v,0x4e));return _mm_cvtss_f32(_mm_max_ps(v,_mm_shuffle_ps(v,v,0xb1)));}
static inline __attribute__((always_inline)) void compute_xi_4rows_k56(
    const float * restrict A, float * restrict out,float *total,float *paired) {
    __m256 e0=_mm256_setzero_ps(),e1=e0,e2=e0,e3=e0;
    __m256 p01=_mm256_setzero_ps(),p23=p01;
    for(int k=0;k<56;k+=8) {
        __m256 a0=_mm256_loadu_ps(A+k),a1=_mm256_loadu_ps(A+128+k);
        __m256 a2=_mm256_loadu_ps(A+256+k),a3=_mm256_loadu_ps(A+384+k);
        e0=_mm256_fmadd_ps(a0,a0,e0);
        e1=_mm256_fmadd_ps(a1,a1,e1);
        e2=_mm256_fmadd_ps(a2,a2,e2);
        e3=_mm256_fmadd_ps(a3,a3,e3);
        p01=_mm256_fmadd_ps(_mm256_shuffle_ps(a0,a1,0x88),_mm256_shuffle_ps(a0,a1,0xDD),p01);
        p23=_mm256_fmadd_ps(_mm256_shuffle_ps(a2,a3,0x88),_mm256_shuffle_ps(a2,a3,0xDD),p23);
    }
    __m128 x=_mm_add_ps(_mm256_castps256_ps128(p01),_mm256_extractf128_ps(p01,1));
    __m128 y=_mm_add_ps(_mm256_castps256_ps128(p23),_mm256_extractf128_ps(p23,1));
    _mm_store_ps(out,_mm_add_ps(_mm_shuffle_ps(x,y,0x88),_mm_shuffle_ps(x,y,0xDD)));
    *paired=max4norm(e0,e1,e2,e3);
    for(int k=56;k<128;k+=8){
        {__m256 v=_mm256_loadu_ps(A+0+k);e0=_mm256_fmadd_ps(v,v,e0);}
        {__m256 v=_mm256_loadu_ps(A+128+k);e1=_mm256_fmadd_ps(v,v,e1);}
        {__m256 v=_mm256_loadu_ps(A+256+k);e2=_mm256_fmadd_ps(v,v,e2);}
        {__m256 v=_mm256_loadu_ps(A+384+k);e3=_mm256_fmadd_ps(v,v,e3);}
    }*total=max4norm(e0,e1,e2,e3);}
static __attribute__((noinline)) void pack_slabs(const float *restrict b,float *restrict pk,float *restrict eta,float*eb,float*hb){
    __m256 neg[1][2]={0},pa[1][2]={0},un[1][2]={0};
    for(int t=0;t<14;t++){
        for(int s=0;s<1;s++)for(int j=0;j<2;j++){
            const float*v=b+16*s+8*j;float*out=pk+2048*s+144*t+8*j;
            {__m256 v0=_mm256_loadu_ps(v+128*(56+5*t));_mm256_store_ps(out+0,v0);un[s][j]=_mm256_fmadd_ps(v0,v0,un[s][j]);}
            {__m256 v0=_mm256_loadu_ps(v+128*(57+5*t));_mm256_store_ps(out+16,v0);un[s][j]=_mm256_fmadd_ps(v0,v0,un[s][j]);}
            {__m256 v0=_mm256_loadu_ps(v+128*(4*t));_mm256_store_ps(out+32,v0);pa[s][j]=_mm256_fmadd_ps(v0,v0,pa[s][j]);__m256 v1=_mm256_loadu_ps(v+128*(4*t+1));_mm256_store_ps(out+48,v1);pa[s][j]=_mm256_fmadd_ps(v1,v1,pa[s][j]);neg[s][j]=_mm256_fnmadd_ps(v0,v1,neg[s][j]);}
            {__m256 v0=_mm256_loadu_ps(v+128*(58+5*t));_mm256_store_ps(out+64,v0);un[s][j]=_mm256_fmadd_ps(v0,v0,un[s][j]);}
            {__m256 v0=_mm256_loadu_ps(v+128*(59+5*t));_mm256_store_ps(out+80,v0);un[s][j]=_mm256_fmadd_ps(v0,v0,un[s][j]);}
            {__m256 v0=_mm256_loadu_ps(v+128*(4*t+2));_mm256_store_ps(out+96,v0);pa[s][j]=_mm256_fmadd_ps(v0,v0,pa[s][j]);__m256 v1=_mm256_loadu_ps(v+128*(4*t+3));_mm256_store_ps(out+112,v1);pa[s][j]=_mm256_fmadd_ps(v1,v1,pa[s][j]);neg[s][j]=_mm256_fnmadd_ps(v0,v1,neg[s][j]);}
            {__m256 v0=_mm256_loadu_ps(v+128*(60+5*t));_mm256_store_ps(out+128,v0);un[s][j]=_mm256_fmadd_ps(v0,v0,un[s][j]);}
        }
    }
    __m256 pe=_mm256_setzero_ps(),all=pe;
    for(int s=0;s<1;s++)for(int j=0;j<2;j++){
        for(int k=0;k<2;k++){__m256 x=_mm256_loadu_ps(b+128*(126+k)+16*s+8*j);
            _mm256_store_ps(pk+2048*s+2016+16*k+8*j,x);un[s][j]=_mm256_fmadd_ps(x,x,un[s][j]);}
        pe=_mm256_max_ps(pe,pa[s][j]);all=_mm256_max_ps(all,pa[s][j]+un[s][j]);_mm256_store_ps(eta+16*s+8*j,neg[s][j]);
    }*eb=vmax(all);*hb=vmax(pe);}
#endif
__attribute__((aligned(64))) void challenge_gemm(const float *restrict A,const float *restrict B,float *restrict C,int M,int N,int K){
#if defined(__AVX2__) && defined(__FMA__)
    if(M==128&&N==128&&K==128){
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


        _Alignas(64) float packs[2*2048],neg[2*16],xi128[128];float ea=0,ha=0,eb=0,hb=0;
        for(int jc0=0;jc0<128;jc0+=32){
            for(int s=0;s<2;s++){float e,h;pack_slabs(B+jc0+16*s,packs+2048*s,neg+16*s,&e,&h);if(e>eb)eb=e;if(h>hb)hb=h;}
            for(int ib=0;ib<128;ib+=16){
                if(!jc0)for(int i=ib;i<ib+16;i+=4){float e,h;compute_xi_4rows_k56(A+i*128,xi128+i,&e,&h);if(e>ea)ea=e;if(h>ha)ha=h;}
                for(int s=0;s<2;s++){
                    int jc=jc0+16*s;float *Bp128=packs+2048*s,*neg_eta128=neg+16*s;
                    for(int i=ib;i<ib+16;i+=4){
                        if(jc0+32<128){const float *pn=B+128*i+jc+32;
                            _mm_prefetch((const char*)pn,_MM_HINT_T0);_mm_prefetch((const char*)(pn+128),_MM_HINT_T0);
                            _mm_prefetch((const char*)(pn+256),_MM_HINT_T0);_mm_prefetch((const char*)(pn+384),_MM_HINT_T0);}
                        const float*at=A+i*128,*as=at+56,*bp=Bp128,*xp=xi128+i;float*cp=C+i*128+jc;ptrdiff_t gcnt=14;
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
            }
        }
        unsigned ia,ib;__builtin_memcpy(&ia,&ea,4);__builtin_memcpy(&ib,&eb,4);
        if(ia>=0x73800000u||ib>=0x73800000u){exact_gemm(A,B,C,128,128,128);return;}
        const double u=0x1p-24,tol=0x1p-14,inflate=1.00004;
        double dot=__builtin_sqrt(((double)ea*inflate+1e-35)*((double)eb*inflate+1e-35));
        double sum_pair=((double)ha+(double)hb)*inflate+1e-35;
        double error=u*inflate*(102.0*dot+116.0*sum_pair)+1e-15;
        if(error>tol&&!norm_at_least(C,16384,(float)(error*(1.+tol)/tol)*1.000001f)){
            gemm_fallback(A,B,C,128,128,128);
            error=u*inflate*256*dot+1e-15;
            if(error>tol&&!norm_at_least(C,16384,(float)(error*(1.+tol)/tol)*1.000001f))repair128(A,B,C);
        }
        return;
    }
    if(M<=0||N<=0)return;if(K<=0){for(size_t i=0;i<(size_t)M*N;i++)C[i]=0;return;}
    exact_gemm(A,B,C,M,N,K);
#else
    if(M<=0||N<=0)return;if(K<=0){for(size_t i=0;i<(size_t)M*N;i++)C[i]=0;return;}
    for(int i=0;i<M;i++)for(int j=0;j<N;j++)C[(size_t)i*N+j]=exact_dot(A+(size_t)i*K,B+j,K,N);
#endif
}
