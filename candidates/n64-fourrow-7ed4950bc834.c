/* Cinna Davis, adapted from Davis #332 (https://autoprize.org/api/submission?id=332) and kosters #251 (https://autoprize.org/api/submission?id=251). The packed pair and ordinary B streams may be traversed independently. Operand norms bound the forward error of the paired FP32 update. */
#include <stdint.h>
/*
 * The four-row stripe traversal is adapted from Davis's AutoPrize #525
 * (https://autoprize.org/api/submission?id=525) and its direct B-view port
 * in parent-mix/directstripe.py. That lineage includes tcb_dna's #456
 * (https://autoprize.org/api/submission?id=456).
 *
 * This 64x64 specialization reads A and B in their native row-major layout.
 * A four-row stripe is evaluated as 24, 24, and 16 output columns.
 * All tile accumulators stay in registers until the final stores.
 */
#include <stddef.h>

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
static inline float exact_dot64(const float *a,const float *b){return exact_dot(a,b,64,64);}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)

#define CLEAR(REG) "vxorps %%" #REG ", %%" #REG ", %%" #REG "\n\t"
#define LOAD_B(K, J, REG) "vmovups 256*" #K "+" #J "(%[b]), %%" #REG "\n\t"
#define LOAD_A(K, ROW, REG) "vbroadcastss 4*" #K "+" #ROW "(%[a]), %%" #REG "\n\t"
#define FMA(B, A, C) "vfmadd231ps %%" #B ", %%" #A ", %%" #C "\n\t"
#define STORE(REG, OFFSET) "vmovups %%" #REG ", " #OFFSET "(%[c])\n\t"

#define ROW24(K, ROW, C0, C1, C2)                                      \
    LOAD_A(K, ROW, ymm15) FMA(ymm12, ymm15, C0) FMA(ymm13, ymm15, C1)   \
    FMA(ymm14, ymm15, C2)

#define DEPTH24(K)                                                     \
    LOAD_B(K, 0, ymm12) LOAD_B(K, 32, ymm13) LOAD_B(K, 64, ymm14)       \
    ROW24(K, 0, ymm0, ymm1, ymm2)                                      \
    ROW24(K, 256, ymm3, ymm4, ymm5)                                    \
    ROW24(K, 512, ymm6, ymm7, ymm8)                                    \
    ROW24(K, 768, ymm9, ymm10, ymm11)

#define ROW16(K, ROW, C0, C1)                                          \
    LOAD_A(K, ROW, ymm10) FMA(ymm8, ymm10, C0) FMA(ymm9, ymm10, C1)

#define DEPTH16(K)                                                     \
    LOAD_B(K, 0, ymm8) LOAD_B(K, 32, ymm9)                               \
    ROW16(K, 0, ymm0, ymm1)                                            \
    ROW16(K, 256, ymm2, ymm3)                                          \
    ROW16(K, 512, ymm4, ymm5)                                          \
    ROW16(K, 768, ymm6, ymm7)

/* Each iteration takes four FP32 values from each of four A rows and
 * four 256-byte B rows. Only the pointers and vector registers advance. */
#define FOUR_DEPTH_STEPS(STEP)                                         \
    ".p2align 5\n\t" "1:\n\t"                                          \
    STEP(0) STEP(1) STEP(2) STEP(3)                                     \
    "addq $16, %[a]\n\t" "addq $1024, %[b]\n\t"                         \
    "cmpq %[end], %[a]\n\t" "jne 1b\n\t"

static inline __attribute__((always_inline)) void tile_4x24(
    const float *a, const float *b, float *c) {
    const float *end = a + 64;
    __asm__ volatile (
        CLEAR(ymm0) CLEAR(ymm1) CLEAR(ymm2) CLEAR(ymm3)
        CLEAR(ymm4) CLEAR(ymm5) CLEAR(ymm6) CLEAR(ymm7)
        CLEAR(ymm8) CLEAR(ymm9) CLEAR(ymm10) CLEAR(ymm11)
        FOUR_DEPTH_STEPS(DEPTH24)
        STORE(ymm0, 0)   STORE(ymm1, 32)  STORE(ymm2, 64)
        STORE(ymm3, 256) STORE(ymm4, 288) STORE(ymm5, 320)
        STORE(ymm6, 512) STORE(ymm7, 544) STORE(ymm8, 576)
        STORE(ymm9, 768) STORE(ymm10, 800) STORE(ymm11, 832)
        : [a] "+&r" (a), [b] "+&r" (b)
        : [end] "r" (end), [c] "r" (c)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
          "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14",
          "ymm15", "cc", "memory"
    );
}

static inline __attribute__((always_inline)) void tile_4x16(
    const float *a, const float *b, float *c) {
    const float *end = a + 64;
    __asm__ volatile (
        CLEAR(ymm0) CLEAR(ymm1) CLEAR(ymm2) CLEAR(ymm3)
        CLEAR(ymm4) CLEAR(ymm5) CLEAR(ymm6) CLEAR(ymm7)
        FOUR_DEPTH_STEPS(DEPTH16)
        STORE(ymm0, 0)   STORE(ymm1, 32)
        STORE(ymm2, 256) STORE(ymm3, 288)
        STORE(ymm4, 512) STORE(ymm5, 544)
        STORE(ymm6, 768) STORE(ymm7, 800)
        : [a] "+&r" (a), [b] "+&r" (b)
        : [end] "r" (end), [c] "r" (c)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
          "ymm8", "ymm9", "ymm10", "cc", "memory"
    );
}

static void product64(const float *a, const float *b, float *c) {
    for (int i = 0; i < 64; i += 4) {
        const float *left = a + i * 64;
        float *out = c + i * 64;
        for (int j = 0; j < 48; j += 24)
            tile_4x24(left, b + j, out + j);
        tile_4x16(left, b + 48, out + 48);
    }
}

#undef FOUR_DEPTH_STEPS
#undef DEPTH16
#undef ROW16
#undef DEPTH24
#undef ROW24
#undef STORE
#undef FMA
#undef LOAD_A
#undef LOAD_B
#undef CLEAR
#endif


/* Extends kosters, AutoPrize #251, https://autoprize.org/api/submission?id=251. Davis version: striped correction reduction and unrolled packed-panel construction, advance-load paired B vectors during ordinary multiply. */
#include <stddef.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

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
static __attribute__((noinline)) void exact64(const float*a,const float*b,float*c){
    for(int i=0;i<64;++i)for(int j=0;j<64;++j)c[64*i+j]=exact_dot64(a+64*i,b+j);
}

static inline __attribute__((always_inline)) void compute_xi_4rows_k42(
    const float * restrict A, float * restrict out, float *limit) {
    __m256 a0 = _mm256_loadu_ps(A +   0), a1 = _mm256_loadu_ps(A +  64);
    __m256 a2 = _mm256_loadu_ps(A + 128), a3 = _mm256_loadu_ps(A + 192);
    __m256 e0=a0*a0,e1=a1*a1,e2=a2*a2,e3=a3*a3;
    __m256 p01 = _mm256_mul_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD));
    __m256 p23 = _mm256_mul_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD));
    for (int k = 8; k < 40; k += 8) {
        a0 = _mm256_loadu_ps(A +   0 + k); a1 = _mm256_loadu_ps(A +  64 + k);
        a2 = _mm256_loadu_ps(A + 128 + k); a3 = _mm256_loadu_ps(A + 192 + k);
        e0=_mm256_fmadd_ps(a0,a0,e0);e1=_mm256_fmadd_ps(a1,a1,e1);
        e2=_mm256_fmadd_ps(a2,a2,e2);e3=_mm256_fmadd_ps(a3,a3,e3);
        p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD), p01);
        p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD), p23);
    }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
    __m128 sum40 = _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD));

    __m128 t0 = _mm_castpd_ps(_mm_loadl_pd(_mm_setzero_pd(), (const double *)(A +  40)));
    t0 = _mm_castpd_ps(_mm_loadh_pd(_mm_castps_pd(t0), (const double *)(A + 104)));
    __m128 t1 = _mm_castpd_ps(_mm_loadl_pd(_mm_setzero_pd(), (const double *)(A + 168)));
    t1 = _mm_castpd_ps(_mm_loadh_pd(_mm_castps_pd(t1), (const double *)(A + 232)));
    __m128 res = _mm_fmadd_ps(_mm_shuffle_ps(t0, t1, 0x88), _mm_shuffle_ps(t0, t1, 0xDD), sum40);
    _mm_store_ps(out, res);
    for(int k=40;k<64;k+=8){
        a0=_mm256_loadu_ps(A+k);a1=_mm256_loadu_ps(A+64+k);a2=_mm256_loadu_ps(A+128+k);a3=_mm256_loadu_ps(A+192+k);
        e0=_mm256_fmadd_ps(a0,a0,e0);e1=_mm256_fmadd_ps(a1,a1,e1);
        e2=_mm256_fmadd_ps(a2,a2,e2);e3=_mm256_fmadd_ps(a3,a3,e3);
    }
    __m256 t=_mm256_hadd_ps(_mm256_hadd_ps(e0,e1),_mm256_hadd_ps(e2,e3));
    __m128 energies=_mm_add_ps(_mm256_castps256_ps128(t),_mm256_extractf128_ps(t,1));
    energies=_mm_max_ps(energies,_mm_shuffle_ps(energies,energies,0x4e));
    *limit=_mm_cvtss_f32(_mm_max_ps(energies,_mm_shuffle_ps(energies,energies,0xb1)));
}

static __attribute__((noinline)) float pack_first(const float *a,const float *b,float *c,float *Bp64,float *neg_eta64) {
      const float *as=a+42,*at=a,*bs=b+2688,*bt=b;
      float *out=Bp64; int count=5;
      __asm__ volatile(
        "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
        "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
        "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
        "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
        "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
        "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
        "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
        "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
        "vxorps %%ymm8, %%ymm8, %%ymm8\n\t"
        "vxorps %%ymm9, %%ymm9, %%ymm9\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vmovups 0(%[bs]), %%ymm10\n\t"
        "vmovups 32(%[bs]), %%ymm11\n\t"
        "vbroadcastss 0(%[as]), %%ymm14\n\t"
        "vbroadcastss 256(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 512(%[as]), %%ymm14\n\t"
        "vmovaps %%ymm10, 0(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 768(%[as]), %%ymm15\n\t"
        "vmovaps %%ymm11, 32(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 0(%[bt]), %%ymm10\n\t"
        "vmovups 32(%[bt]), %%ymm11\n\t"
        "vbroadcastss 0(%[at]), %%ymm14\n\t"
        "vbroadcastss 256(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 512(%[at]), %%ymm14\n\t"
        "vmovaps %%ymm10, 64(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 768(%[at]), %%ymm15\n\t"
        "vmovaps %%ymm11, 96(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 256(%[bt]), %%ymm12\n\t"
        "vmovups 288(%[bt]), %%ymm13\n\t"
        "vfnmadd231ps %%ymm10, %%ymm12, %%ymm8\n\t"
        "vfnmadd231ps %%ymm11, %%ymm13, %%ymm9\n\t"
        "vbroadcastss 4(%[at]), %%ymm14\n\t"
        "vbroadcastss 260(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 516(%[at]), %%ymm14\n\t"
        "vmovaps %%ymm12, 128(%[out])\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 772(%[at]), %%ymm15\n\t"
        "vmovaps %%ymm13, 160(%[out])\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vmovups 256(%[bs]), %%ymm10\n\t"
        "vmovups 288(%[bs]), %%ymm11\n\t"
        "vbroadcastss 4(%[as]), %%ymm14\n\t"
        "vbroadcastss 260(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 516(%[as]), %%ymm14\n\t"
        "vmovaps %%ymm10, 192(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 772(%[as]), %%ymm15\n\t"
        "vmovaps %%ymm11, 224(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 512(%[bt]), %%ymm10\n\t"
        "vmovups 544(%[bt]), %%ymm11\n\t"
        "vbroadcastss 8(%[at]), %%ymm14\n\t"
        "vbroadcastss 264(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 520(%[at]), %%ymm14\n\t"
        "vmovaps %%ymm10, 256(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 776(%[at]), %%ymm15\n\t"
        "vmovaps %%ymm11, 288(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 768(%[bt]), %%ymm12\n\t"
        "vmovups 800(%[bt]), %%ymm13\n\t"
        "vfnmadd231ps %%ymm10, %%ymm12, %%ymm8\n\t"
        "vfnmadd231ps %%ymm11, %%ymm13, %%ymm9\n\t"
        "vbroadcastss 12(%[at]), %%ymm14\n\t"
        "vbroadcastss 268(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 524(%[at]), %%ymm14\n\t"
        "vmovaps %%ymm12, 320(%[out])\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 780(%[at]), %%ymm15\n\t"
        "vmovaps %%ymm13, 352(%[out])\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vmovups 512(%[bs]), %%ymm10\n\t"
        "vmovups 544(%[bs]), %%ymm11\n\t"
        "vbroadcastss 8(%[as]), %%ymm14\n\t"
        "vbroadcastss 264(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 520(%[as]), %%ymm14\n\t"
        "vmovaps %%ymm10, 384(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 776(%[as]), %%ymm15\n\t"
        "vmovaps %%ymm11, 416(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 1024(%[bt]), %%ymm10\n\t"
        "vmovups 1056(%[bt]), %%ymm11\n\t"
        "vbroadcastss 16(%[at]), %%ymm14\n\t"
        "vbroadcastss 272(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 528(%[at]), %%ymm14\n\t"
        "vmovaps %%ymm10, 448(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 784(%[at]), %%ymm15\n\t"
        "vmovaps %%ymm11, 480(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 1280(%[bt]), %%ymm12\n\t"
        "vmovups 1312(%[bt]), %%ymm13\n\t"
        "vfnmadd231ps %%ymm10, %%ymm12, %%ymm8\n\t"
        "vfnmadd231ps %%ymm11, %%ymm13, %%ymm9\n\t"
        "vbroadcastss 20(%[at]), %%ymm14\n\t"
        "vbroadcastss 276(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 532(%[at]), %%ymm14\n\t"
        "vmovaps %%ymm12, 512(%[out])\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 788(%[at]), %%ymm15\n\t"
        "vmovaps %%ymm13, 544(%[out])\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vmovups 768(%[bs]), %%ymm10\n\t"
        "vmovups 800(%[bs]), %%ymm11\n\t"
        "vbroadcastss 12(%[as]), %%ymm14\n\t"
        "vbroadcastss 268(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 524(%[as]), %%ymm14\n\t"
        "vmovaps %%ymm10, 576(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 780(%[as]), %%ymm15\n\t"
        "vmovaps %%ymm11, 608(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 1536(%[bt]), %%ymm10\n\t"
        "vmovups 1568(%[bt]), %%ymm11\n\t"
        "vbroadcastss 24(%[at]), %%ymm14\n\t"
        "vbroadcastss 280(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 536(%[at]), %%ymm14\n\t"
        "vmovaps %%ymm10, 640(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 792(%[at]), %%ymm15\n\t"
        "vmovaps %%ymm11, 672(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 1792(%[bt]), %%ymm12\n\t"
        "vmovups 1824(%[bt]), %%ymm13\n\t"
        "vfnmadd231ps %%ymm10, %%ymm12, %%ymm8\n\t"
        "vfnmadd231ps %%ymm11, %%ymm13, %%ymm9\n\t"
        "vbroadcastss 28(%[at]), %%ymm14\n\t"
        "vbroadcastss 284(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 540(%[at]), %%ymm14\n\t"
        "vmovaps %%ymm12, 704(%[out])\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 796(%[at]), %%ymm15\n\t"
        "vmovaps %%ymm13, 736(%[out])\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "addq $16, %[as]\n\t"
        "addq $32, %[at]\n\t"
        "addq $1024, %[bs]\n\t"
        "addq $2048, %[bt]\n\t"
        "addq $768, %[out]\n\t"
        "dec %k[cnt]\n\t"
        "jne 1b\n\t"
        "vmovups 0(%[bs]), %%ymm10\n\t"
        "vmovups 32(%[bs]), %%ymm11\n\t"
        "vbroadcastss 0(%[as]), %%ymm14\n\t"
        "vbroadcastss 256(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 512(%[as]), %%ymm14\n\t"
        "vmovaps %%ymm10, 0(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 768(%[as]), %%ymm15\n\t"
        "vmovaps %%ymm11, 32(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 0(%[bt]), %%ymm10\n\t"
        "vmovups 32(%[bt]), %%ymm11\n\t"
        "vbroadcastss 0(%[at]), %%ymm14\n\t"
        "vbroadcastss 256(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 512(%[at]), %%ymm14\n\t"
        "vmovaps %%ymm10, 64(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 768(%[at]), %%ymm15\n\t"
        "vmovaps %%ymm11, 96(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups 256(%[bt]), %%ymm12\n\t"
        "vmovups 288(%[bt]), %%ymm13\n\t"
        "vfnmadd231ps %%ymm10, %%ymm12, %%ymm8\n\t"
        "vfnmadd231ps %%ymm11, %%ymm13, %%ymm9\n\t"
        "vbroadcastss 4(%[at]), %%ymm14\n\t"
        "vbroadcastss 260(%[at]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 516(%[at]), %%ymm14\n\t"
        "vmovaps %%ymm12, 128(%[out])\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 772(%[at]), %%ymm15\n\t"
        "vmovaps %%ymm13, 160(%[out])\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vmovups 256(%[bs]), %%ymm10\n\t"
        "vmovups 288(%[bs]), %%ymm11\n\t"
        "vbroadcastss 4(%[as]), %%ymm14\n\t"
        "vbroadcastss 260(%[as]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 516(%[as]), %%ymm14\n\t"
        "vmovaps %%ymm10, 192(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 772(%[as]), %%ymm15\n\t"
        "vmovaps %%ymm11, 224(%[out])\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
        "vmovups %%ymm0, 0(%[c])\n\t"
        "vmovups %%ymm1, 32(%[c])\n\t"
        "vmovups %%ymm2, 256(%[c])\n\t"
        "vmovups %%ymm3, 288(%[c])\n\t"
        "vmovups %%ymm4, 512(%[c])\n\t"
        "vmovups %%ymm5, 544(%[c])\n\t"
        "vmovups %%ymm6, 768(%[c])\n\t"
        "vmovups %%ymm7, 800(%[c])\n\t"
        "vmovaps %%ymm8, 0(%[neg])\n\t"
        "vmovaps %%ymm9, 32(%[neg])\n\t"
        : [as] "+&r"(as),[at] "+&r"(at),[bs] "+&r"(bs),[bt] "+&r"(bt),
          [out] "+&r"(out),[cnt] "+&r"(count)
        : [c] "r"(c),[neg] "r"(neg_eta64)
        : "cc","memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
    __m256 e0[4]={0},e1[4]={0};
    for(int k=0;k<64;k+=4){
        for(int q=0;q<4;q++){
            __m256 lo=_mm256_loadu_ps(b+64*(k+q)),hi=_mm256_loadu_ps(b+64*(k+q)+8);
            e0[q]=_mm256_fmadd_ps(lo,lo,e0[q]);e1[q]=_mm256_fmadd_ps(hi,hi,e1[q]);
        }
    }
    __m256 e=_mm256_max_ps((e0[0]+e0[1])+(e0[2]+e0[3]),(e1[0]+e1[1])+(e1[2]+e1[3]));
    __m128 v=_mm_max_ps(_mm256_castps256_ps128(e),_mm256_extractf128_ps(e,1));
    v=_mm_max_ps(v,_mm_shuffle_ps(v,v,0x4e));return _mm_cvtss_f32(_mm_max_ps(v,_mm_shuffle_ps(v,v,0xb1)));}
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
    for(int i=0;i<M;++i)
        for(int j=0;j<N;++j)
            C[(size_t)i*N+j]=exact_dot(A+(size_t)i*K,B+j,K,(size_t)N);
}

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C, int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 64) | (N ^ 64) | (K ^ 64)) == 0, 1)) {
        _Alignas(64) float Bp64[1024],xi64[64],neg_eta64[16],ae[16]={0};float ea=0,eb=0;
        for(int i=0;i<64;i+=4)compute_xi_4rows_k42(A+64*i,xi64+i,ae+i/4);
        for(int i=0;i<16;i++)if(ae[i]>ea)ea=ae[i];

        #pragma GCC unroll 1
        for (int jc = 0; jc < 64; jc += 16) {
            float ebj=pack_first(A,B+jc,C+jc,Bp64,neg_eta64);if(ebj>eb)eb=ebj;
            const float *at = A + 256, *as = A + 298, *bp = Bp64, *xp = xi64 + 4;
            float *cp = C + 256 + jc;
            ptrdiff_t icnt = 15, gcnt = 0;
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
                "movq $5, %[gcnt]\n\t"
                ".p2align 5\n\t" "1:\n\t"
                BOTH_64(0,0,0,64) BOTH_64(4,192,8,256)
                BOTH_64(8,384,16,448) BOTH_64(12,576,24,640)
                "addq $32,  %[at]\n\t" "addq $16,  %[as]\n\t" "addq $768, %[bp]\n\t"
                "decq %[gcnt]\n\t" "jnz 1b\n\t"
                BOTH_64(0,0,0,64) STD64_K(4, 192)
                "vmovups %%ymm0,   0(%[cp])\n\t" "vmovups %%ymm1,  32(%[cp])\n\t"
                "vmovups %%ymm2, 256(%[cp])\n\t" "vmovups %%ymm3, 288(%[cp])\n\t"
                "vmovups %%ymm4, 512(%[cp])\n\t" "vmovups %%ymm5, 544(%[cp])\n\t"
                "vmovups %%ymm6, 768(%[cp])\n\t" "vmovups %%ymm7, 800(%[cp])\n\t"
                "addq $864, %[at]\n\t" "addq $944, %[as]\n\t" "subq $3840, %[bp]\n\t"
                "addq $16,  %[xp]\n\t" "addq $1024, %[cp]\n\t"
                "decq %[icnt]\n\t" "jnz 2b\n\t"
                : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [xp] "+r"(xp), [cp] "+r"(cp), [icnt] "+r"(icnt), [gcnt] "+r"(gcnt)
                : [ne] "r"(neg_eta64)
                : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
            );
        }
        unsigned ia,ib;__builtin_memcpy(&ia,&ea,4);__builtin_memcpy(&ib,&eb,4);
        if(ia>=0x73800000u||ib>=0x73800000u){exact64(A,B,C);return;}
        double ra=(double)ea*1.00002+1e-35,rb=(double)eb*1.00002+1e-35;
        double dot=__builtin_sqrt(ra*rb),tol=0x1p-14;
        double err=0x1p-24*1.00002*(56.0*(ra+rb)+45.0*dot)+1e-15;
        if(err>tol&&!norm_at_least(C,4096,(float)(err*((1.+tol)/tol))*1.000001f)){
            product64(A,B,C);
            double e=0x1p-24*1.00002*64.0*dot+1e-15;
            if(e>tol&&!norm_at_least(C,4096,(float)(e*((1.+tol)/tol))*1.000001f))exact64(A,B,C);
        }
        return;
    }
#endif
    if(M<=0||N<=0)return;if(K<=0){for(size_t u=0;u<(size_t)M*N;++u)C[u]=0;return;}
    gemm_fallback(A, B, C, M, N, K);
}
