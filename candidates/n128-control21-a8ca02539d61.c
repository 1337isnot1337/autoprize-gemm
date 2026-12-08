/* Cinna Davis. Mixed 4x16 microkernel derived from runner2 #751 (https://autoprize.org/api/submission?id=751). Packed inputs are local to the call. */
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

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
static __attribute__((noinline)) void row_data(const float *a,float*xi,float*ae,float*ah){
    float max_en=0,max_abs=0;
    for(int i=0;i<128;i++,a+=128){
        float sum=0,ab=0,en=0;
        for(int t=0;t<14;t++){
            {float p=a[4*t]*a[4*t+1];sum+=p;ab+=__builtin_fabsf(p);}
            if(t&1)            {float p=a[4*t+2]*a[4*t+2+1];sum+=p;ab+=__builtin_fabsf(p);}
        }
        for(int t=0;t<128;t++)en+=a[t]*a[t];
        xi[i]=sum;if(en>max_en)max_en=en;if(ab>max_abs)max_abs=ab;
    }
    *ae=max_en;*ah=max_abs;}
static float hmax(__m256 x){
    __m128 v=_mm_max_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    v=_mm_max_ps(v,_mm_shuffle_ps(v,v,0x4e));return _mm_cvtss_f32(_mm_max_ps(v,_mm_shuffle_ps(v,v,0xb1)));}
static __attribute__((noinline)) void pack(const float*b,float *pk,float *eta,float*eb,float*hb){
    __m256 a[2][2]={0},h[2][2]={0},e[2][3]={0};
    const __m256 mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for(int t=0;t<14;t++){
        for(int j=0;j<2;j++){
            __m256 v0=_mm256_loadu_ps(b+128*(56+5*t)+8*j);_mm256_store_ps(pk+144*t+16*0+8*j,v0);e[j][0]=_mm256_fmadd_ps(v0,v0,e[j][0]);
            __m256 v1=_mm256_loadu_ps(b+128*(57+5*t)+8*j);_mm256_store_ps(pk+144*t+16*1+8*j,v1);e[j][1]=_mm256_fmadd_ps(v1,v1,e[j][1]);
            __m256 v2=_mm256_loadu_ps(b+128*(4*t)+8*j);_mm256_store_ps(pk+144*t+16*2+8*j,v2);e[j][2]=_mm256_fmadd_ps(v2,v2,e[j][2]);
            __m256 v3=_mm256_loadu_ps(b+128*(4*t+1)+8*j);_mm256_store_ps(pk+144*t+16*3+8*j,v3);e[j][0]=_mm256_fmadd_ps(v3,v3,e[j][0]);
            __m256 v4=_mm256_loadu_ps(b+128*(58+5*t)+8*j);_mm256_store_ps(pk+144*t+16*4+8*j,v4);e[j][1]=_mm256_fmadd_ps(v4,v4,e[j][1]);
            __m256 v5=_mm256_loadu_ps(b+128*(59+5*t)+8*j);_mm256_store_ps(pk+144*t+16*5+8*j,v5);e[j][2]=_mm256_fmadd_ps(v5,v5,e[j][2]);
            __m256 v6=_mm256_loadu_ps(b+128*(4*t+2)+8*j);_mm256_store_ps(pk+144*t+16*6+8*j,v6);e[j][0]=_mm256_fmadd_ps(v6,v6,e[j][0]);
            __m256 v7=_mm256_loadu_ps(b+128*(4*t+3)+8*j);_mm256_store_ps(pk+144*t+16*7+8*j,v7);e[j][1]=_mm256_fmadd_ps(v7,v7,e[j][1]);
            __m256 v8=_mm256_loadu_ps(b+128*(60+5*t)+8*j);_mm256_store_ps(pk+144*t+16*8+8*j,v8);e[j][2]=_mm256_fmadd_ps(v8,v8,e[j][2]);
            {__m256 v=v2*v3;a[j][0]=_mm256_fnmadd_ps(v2,v3,a[j][0]);h[j][0]+=_mm256_and_ps(v,mask);}
            if(t&1)            {__m256 v=v6*v7;a[j][1]=_mm256_fnmadd_ps(v6,v7,a[j][1]);h[j][1]+=_mm256_and_ps(v,mask);}
        }
    }
    for(int j=0;j<2;j++){
        for(int k=0;k<2;k++){__m256 x=_mm256_loadu_ps(b+128*(126+k)+8*j);_mm256_store_ps(pk+2016+16*k+8*j,x);e[j][0]=_mm256_fmadd_ps(x,x,e[j][0]);}
        _mm256_store_ps(eta+8*j,a[j][0]+a[j][1]);
    }
    *eb=hmax(_mm256_max_ps((e[0][0]+e[0][1])+e[0][2],(e[1][0]+e[1][1])+e[1][2]));
    *hb=hmax(_mm256_max_ps(h[0][0]+h[0][1],h[1][0]+h[1][1]));}
#endif
__attribute__((hot, aligned(64))) void challenge_gemm(const float *restrict A,const float *restrict B,float *restrict C,int M,int N,int K){
#if defined(__AVX2__) && defined(__FMA__)
    if(M==128&&N==128&&K==128){
        _Alignas(64) float xi[128],eta[16],pk[2048];float ea,ha,eb=0,hb=0;
        row_data(A,xi,&ea,&ha);
        for(int jc=0;jc<128;jc+=16){float e,h;pack(B+jc,pk,eta,&e,&h);if(e>eb)eb=e;if(h>hb)hb=h;
          for(int i=0;i<128;i+=4){
            const float *at=A+i*128,*as=at+56,*bp0=pk+32,*bp1=pk+96,*bp2=pk+144;
            int gc=7;float *cp=C+i*128+jc;const float*xp=xi+i;
            __asm__ volatile(
                "vmovaps 0(%[ne]), %%ymm8\n\t"
                "vmovaps 32(%[ne]), %%ymm9\n\t"
                "vbroadcastss 0(%[xp]), %%ymm12\n\t"
                "vsubps %%ymm12, %%ymm8, %%ymm0\n\t"
                "vsubps %%ymm12, %%ymm9, %%ymm1\n\t"
                "vbroadcastss 4(%[xp]), %%ymm13\n\t"
                "vsubps %%ymm13, %%ymm8, %%ymm2\n\t"
                "vsubps %%ymm13, %%ymm9, %%ymm3\n\t"
                "vbroadcastss 8(%[xp]), %%ymm14\n\t"
                "vsubps %%ymm14, %%ymm8, %%ymm4\n\t"
                "vsubps %%ymm14, %%ymm9, %%ymm5\n\t"
                "vbroadcastss 12(%[xp]), %%ymm15\n\t"
                "vsubps %%ymm15, %%ymm8, %%ymm6\n\t"
                "vsubps %%ymm15, %%ymm9, %%ymm7\n\t"
                ".p2align 5\n\t"
                "1:\n\t"
                "vmovaps -128(%[bp0]), %%ymm8\n\t"
                "vmovaps -96(%[bp0]), %%ymm9\n\t"
                "vmovaps -64(%[bp0]), %%ymm10\n\t"
                "vmovaps -32(%[bp0]), %%ymm11\n\t"
                "vbroadcastss 0(%[as]), %%ymm12\n\t"
                "vbroadcastss 4(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm0\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm1\n\t"
                "vbroadcastss 512(%[as]), %%ymm12\n\t"
                "vbroadcastss 516(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm2\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm3\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"
                "vbroadcastss 1024(%[as]), %%ymm12\n\t"
                "vbroadcastss 1028(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm4\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm5\n\t"
                "vbroadcastss 1536(%[as]), %%ymm12\n\t"
                "vbroadcastss 1540(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm6\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm7\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm6\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
                "vmovaps 0(%[bp0]), %%ymm8\n\t"
                "vmovaps 32(%[bp0]), %%ymm9\n\t"
                "vmovaps 64(%[bp0]), %%ymm10\n\t"
                "vmovaps 96(%[bp0]), %%ymm11\n\t"
                "vbroadcastss 0(%[at]), %%ymm12\n\t"
                "vbroadcastss 4(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t"
                "vbroadcastss 512(%[at]), %%ymm12\n\t"
                "vbroadcastss 516(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t"
                "vbroadcastss 1024(%[at]), %%ymm12\n\t"
                "vbroadcastss 1028(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
                "vbroadcastss 1536(%[at]), %%ymm12\n\t"
                "vbroadcastss 1540(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
                "vmovaps -128(%[bp1]), %%ymm8\n\t"
                "vmovaps -96(%[bp1]), %%ymm9\n\t"
                "vmovaps -64(%[bp1]), %%ymm10\n\t"
                "vmovaps -32(%[bp1]), %%ymm11\n\t"
                "vbroadcastss 8(%[as]), %%ymm12\n\t"
                "vbroadcastss 12(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm0\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm1\n\t"
                "vbroadcastss 520(%[as]), %%ymm12\n\t"
                "vbroadcastss 524(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm2\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm3\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"
                "vbroadcastss 1032(%[as]), %%ymm12\n\t"
                "vbroadcastss 1036(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm4\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm5\n\t"
                "vbroadcastss 1544(%[as]), %%ymm12\n\t"
                "vbroadcastss 1548(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm6\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm7\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm6\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
                "vmovaps 0(%[bp1]), %%ymm8\n\t"
                "vmovaps 32(%[bp1]), %%ymm9\n\t"
                "vmovaps 64(%[bp1]), %%ymm10\n\t"
                "vmovaps 96(%[bp1]), %%ymm11\n\t"
                "vbroadcastss 8(%[at]), %%ymm12\n\t"
                "vbroadcastss 12(%[at]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm0\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm1\n\t"
                "vbroadcastss 520(%[at]), %%ymm12\n\t"
                "vbroadcastss 524(%[at]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm2\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm3\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"
                "vbroadcastss 1032(%[at]), %%ymm12\n\t"
                "vbroadcastss 1036(%[at]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm4\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm5\n\t"
                "vbroadcastss 1544(%[at]), %%ymm12\n\t"
                "vbroadcastss 1548(%[at]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm6\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm7\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm6\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
                "vmovaps -64(%[bp2]), %%ymm8\n\t"
                "vmovaps -32(%[bp2]), %%ymm9\n\t"
                "vbroadcastss 16(%[as]), %%ymm12\n\t"
                "vbroadcastss 528(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
                "vbroadcastss 1040(%[as]), %%ymm14\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
                "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
                "vbroadcastss 1552(%[as]), %%ymm15\n\t"
                "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
                "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
                "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
                "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
                "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
                "vmovaps 448(%[bp0]), %%ymm8\n\t"
                "vmovaps 480(%[bp0]), %%ymm9\n\t"
                "vmovaps 512(%[bp0]), %%ymm10\n\t"
                "vmovaps 544(%[bp0]), %%ymm11\n\t"
                "vbroadcastss 20(%[as]), %%ymm12\n\t"
                "vbroadcastss 24(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm0\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm1\n\t"
                "vbroadcastss 532(%[as]), %%ymm12\n\t"
                "vbroadcastss 536(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm2\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm3\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"
                "vbroadcastss 1044(%[as]), %%ymm12\n\t"
                "vbroadcastss 1048(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm4\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm5\n\t"
                "vbroadcastss 1556(%[as]), %%ymm12\n\t"
                "vbroadcastss 1560(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm6\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm7\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm6\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
                "vmovaps 576(%[bp0]), %%ymm8\n\t"
                "vmovaps 608(%[bp0]), %%ymm9\n\t"
                "vmovaps 640(%[bp0]), %%ymm10\n\t"
                "vmovaps 672(%[bp0]), %%ymm11\n\t"
                "vbroadcastss 16(%[at]), %%ymm12\n\t"
                "vbroadcastss 20(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t"
                "vbroadcastss 528(%[at]), %%ymm12\n\t"
                "vbroadcastss 532(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t"
                "vbroadcastss 1040(%[at]), %%ymm12\n\t"
                "vbroadcastss 1044(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
                "vbroadcastss 1552(%[at]), %%ymm12\n\t"
                "vbroadcastss 1556(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
                "vmovaps 448(%[bp1]), %%ymm8\n\t"
                "vmovaps 480(%[bp1]), %%ymm9\n\t"
                "vmovaps 512(%[bp1]), %%ymm10\n\t"
                "vmovaps 544(%[bp1]), %%ymm11\n\t"
                "vbroadcastss 28(%[as]), %%ymm12\n\t"
                "vbroadcastss 32(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm0\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm1\n\t"
                "vbroadcastss 540(%[as]), %%ymm12\n\t"
                "vbroadcastss 544(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm2\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm3\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"
                "vbroadcastss 1052(%[as]), %%ymm12\n\t"
                "vbroadcastss 1056(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm4\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm5\n\t"
                "vbroadcastss 1564(%[as]), %%ymm12\n\t"
                "vbroadcastss 1568(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm6\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm7\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm6\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
                "vmovaps 576(%[bp1]), %%ymm8\n\t"
                "vmovaps 608(%[bp1]), %%ymm9\n\t"
                "vmovaps 640(%[bp1]), %%ymm10\n\t"
                "vmovaps 672(%[bp1]), %%ymm11\n\t"
                "vbroadcastss 24(%[at]), %%ymm12\n\t"
                "vbroadcastss 28(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm0\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm1\n\t"
                "vbroadcastss 536(%[at]), %%ymm12\n\t"
                "vbroadcastss 540(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm2\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm3\n\t"
                "vbroadcastss 1048(%[at]), %%ymm12\n\t"
                "vbroadcastss 1052(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm4\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm5\n\t"
                "vbroadcastss 1560(%[at]), %%ymm12\n\t"
                "vbroadcastss 1564(%[at]), %%ymm13\n\t"
                "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
                "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
                "vfmadd231ps %%ymm15, %%ymm14, %%ymm6\n\t"
                "vaddps %%ymm11, %%ymm12, %%ymm12\n\t"
                "vaddps %%ymm9, %%ymm13, %%ymm13\n\t"
                "vfmadd231ps %%ymm13, %%ymm12, %%ymm7\n\t"
                "vmovaps 512(%[bp2]), %%ymm8\n\t"
                "vmovaps 544(%[bp2]), %%ymm9\n\t"
                "vbroadcastss 36(%[as]), %%ymm12\n\t"
                "vbroadcastss 548(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
                "vbroadcastss 1060(%[as]), %%ymm14\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
                "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
                "vbroadcastss 1572(%[as]), %%ymm15\n\t"
                "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
                "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
                "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
                "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
                "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"
                "addq $32, %[at]\n\t"
                "addq $40, %[as]\n\t"
                "addq $1152, %[bp0]\n\t"
                "addq $1152, %[bp1]\n\t"
                "addq $1152, %[bp2]\n\t"
                "dec %k[gc]\n\t"
                "jnz 1b\n\t"
                "vmovaps -128(%[bp0]), %%ymm8\n\t"
                "vmovaps -96(%[bp0]), %%ymm9\n\t"
                "vmovaps -64(%[bp0]), %%ymm10\n\t"
                "vmovaps -32(%[bp0]), %%ymm11\n\t"
                "vbroadcastss 0(%[as]), %%ymm12\n\t"
                "vbroadcastss 4(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm0\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm1\n\t"
                "vbroadcastss 512(%[as]), %%ymm12\n\t"
                "vbroadcastss 516(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm2\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm3\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"
                "vbroadcastss 1024(%[as]), %%ymm12\n\t"
                "vbroadcastss 1028(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm4\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm5\n\t"
                "vbroadcastss 1536(%[as]), %%ymm12\n\t"
                "vbroadcastss 1540(%[as]), %%ymm13\n\t"
                "vfmadd231ps %%ymm8, %%ymm12, %%ymm6\n\t"
                "vfmadd231ps %%ymm9, %%ymm12, %%ymm7\n\t"
                "vfmadd231ps %%ymm10, %%ymm13, %%ymm6\n\t"
                "vfmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
                "vmovups %%ymm0, 0(%[cp])\n\t"
                "vmovups %%ymm1, 32(%[cp])\n\t"
                "vmovups %%ymm2, 512(%[cp])\n\t"
                "vmovups %%ymm3, 544(%[cp])\n\t"
                "vmovups %%ymm4, 1024(%[cp])\n\t"
                "vmovups %%ymm5, 1056(%[cp])\n\t"
                "vmovups %%ymm6, 1536(%[cp])\n\t"
                "vmovups %%ymm7, 1568(%[cp])\n\t"
                : [at] "+&r"(at),[as] "+&r"(as),[gc] "+&r"(gc),[bp0] "+&r"(bp0),[bp1] "+&r"(bp1),[bp2] "+&r"(bp2)
                : [ne]"r"(eta),[xp]"r"(xp),[cp]"r"(cp)
                : "cc","memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
          }
        }
        unsigned ia,ib;__builtin_memcpy(&ia,&ea,4);__builtin_memcpy(&ib,&eb,4);
        if(ia>=0x73800000u||ib>=0x73800000u){exact_gemm(A,B,C,128,128,128);return;}
        const double u=0x1p-24,tol=0x1p-14,inflate=1.00004;
        double dot=__builtin_sqrt(((double)ea*inflate+1e-35)*((double)eb*inflate+1e-35));
        double self=((double)ha+(double)hb)*inflate+1e-35;
        double error=u*inflate*(109.0*dot+239.0*self)+1e-15;
        if(error>tol&&!norm_at_least(C,16384,(float)(error*(1.+tol)/tol)*1.000001f)){
            gemm_fallback(A,B,C,128,128,128);
            error=u*inflate*256*dot+1e-15;
            if(error>tol&&!norm_at_least(C,16384,(float)(error*(1.+tol)/tol)*1.000001f))exact_gemm(A,B,C,128,128,128);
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
