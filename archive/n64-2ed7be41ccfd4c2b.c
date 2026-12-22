/* Check the rounded product against an absolute forward-error bound. Ill-conditioned finite products have an exactly accumulated binary32 fallback. */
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


/* Cinna Davis. One Strassen-Winograd layer over row-major quadrants. Each eight-accumulator leaf shares its register state with its successor. Four output quadrants are constructed from seven stores per vector location; selected first products stay in spare registers. */
/* P1-P7 are the seven Strassen-Winograd block products. The contractions below preserve U2=P1+P6 and U3=U2+P7 before completing C22=U3+P5, C12=U2+P5+P3, C21=U3-P4 and C11=P1+P2. */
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
enum{D=64,H=32,R=4,K1=8};
#if defined(__AVX2__) && defined(__FMA__)
/* Integer comparisons preserve NaNs and infinities for the native FMA fallback. */
static inline __attribute__((always_inline)) float absmax64(const float *p){
    __m256i m0=_mm256_setzero_si256(),m1=m0,m2=m0,m3=m0,positive=_mm256_set1_epi32(0x7fffffff);
    for(int i=0;i<4096;i+=32){
        m0=_mm256_max_epu32(m0,_mm256_and_si256(positive,_mm256_loadu_si256((const __m256i *)(p+i))));
        m1=_mm256_max_epu32(m1,_mm256_and_si256(positive,_mm256_loadu_si256((const __m256i *)(p+i+8))));
        m2=_mm256_max_epu32(m2,_mm256_and_si256(positive,_mm256_loadu_si256((const __m256i *)(p+i+16))));
        m3=_mm256_max_epu32(m3,_mm256_and_si256(positive,_mm256_loadu_si256((const __m256i *)(p+i+24))));
    }
    __m256i m=_mm256_max_epu32(_mm256_max_epu32(m0,m1),_mm256_max_epu32(m2,m3));
    __m128i v=_mm_max_epu32(_mm256_castsi256_si128(m),_mm256_extracti128_si256(m,1));
    v=_mm_max_epu32(v,_mm_shuffle_epi32(v,0x4e));v=_mm_max_epu32(v,_mm_shuffle_epi32(v,0xb1));
    return _mm_cvtss_f32(_mm_castsi128_ps(v));
}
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
/* Each finite binary32 product is an integer multiple of 2^-298. Accumulate signed base-2^32 limbs and round the final magnitude once to binary32. */
static float exact_dot64(const float*a,const float*b){
    int64_t limb[19]={0};uint32_t w[19];
    for(int k=0;k<64;++k){
        uint32_t x,y;__builtin_memcpy(&x,a+k,4);__builtin_memcpy(&y,b+64*k,4);
        unsigned ex=(x>>23)&255u,ey=(y>>23)&255u;
        if(ex==255||ey==255){double sum=0;for(int t=0;t<64;++t)sum+=(double)a[t]*(double)b[64*t];return (float)sum;}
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
static __attribute__((noinline)) void exact64(const float*a,const float*b,float*c){
    for(int i=0;i<64;++i)for(int j=0;j<64;++j)c[64*i+j]=exact_dot64(a+64*i,b+j);
}

enum {PAIR_COUNT=8};
static inline float sum8(__m256 v){__m128 a=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));a=_mm_hadd_ps(a,a);return _mm_cvtss_f32(_mm_hadd_ps(a,a));}
static inline float maximum8(__m256 v){__m128 a=_mm_max_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));a=_mm_max_ps(a,_mm_shuffle_ps(a,a,0x4e));return _mm_cvtss_f32(_mm_max_ps(a,_mm_shuffle_ps(a,a,0xb1)));}
static void pack_left_norms(const float*a,float*s,float*e){
    for(int i=0;i<H;i++){
       __m256 acc[7]={0};
       for(int k=0;k<PAIR_COUNT;k+=8){
          const float *v=a+i*D+k;float *d=s+i*H+k;
          __m256 a0=_mm256_loadu_ps(v),a1=_mm256_loadu_ps(v+PAIR_COUNT),a2=_mm256_loadu_ps(v+H*D),a3=_mm256_loadu_ps(v+H*D+PAIR_COUNT);
          __m256 s1=a2+a3,s2=s1-a0,s3=a0-a2,s4=a1-s2;
          _mm256_store_ps(d,s1);_mm256_store_ps(d+H*H,s2);_mm256_store_ps(d+2*H*H,s3);_mm256_store_ps(d+3*H*H,s4);
          __m256 z[7]={a0,a1,s4,a3,s1,s2,s3};
          for(int m=0;m<7;++m)acc[m]=_mm256_fmadd_ps(z[m],z[m],acc[m]);
       }
       for(int m=0;m<7;++m){float x=sum8(acc[m]);if(x>e[m])e[m]=x;}
    }
}
static void pack_right_norms(const float*b,float*t,float*e){
    for(int j=0;j<16;j+=8){
       __m256 acc[7]={0};
       for(int k=0;k<PAIR_COUNT;k++){
          const float *v=b+k*D+j;float *d=t+k*16+j;
          __m256 b0=_mm256_loadu_ps(v),b1=_mm256_loadu_ps(v+H),b2=_mm256_loadu_ps(v+PAIR_COUNT*D),b3=_mm256_loadu_ps(v+PAIR_COUNT*D+H);
          __m256 t1=b1-b0,t2=b3-t1,t3=b3-b1,t4=t2-b2;
          _mm256_store_ps(d,t1);_mm256_store_ps(d+H*16,t2);_mm256_store_ps(d+2*H*16,t3);_mm256_store_ps(d+3*H*16,t4);
          __m256 z[7]={b0,b2,b3,t4,t1,t2,t3};
          for(int m=0;m<7;++m)acc[m]=_mm256_fmadd_ps(z[m],z[m],acc[m]);
       }
       for(int m=0;m<7;++m){float x=maximum8(acc[m]);if(x>e[m])e[m]=x;}
    }
}
/* One depth of an ordinary four-row, sixteen-column outer product. AS and BS are row strides in bytes. */
#define RANK7_STEP(K,AS,BS,OP) \
    "vmovups " "(" #K ")*(" #BS ")(%[bp]), %%ymm8\n\t" \
    "vmovups " "(" #K ")*(" #BS ")+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " "(" #K ")*4(%[ap]), %%ymm10\n\t" \
    "vbroadcastss " "(" #AS ")+(" #K ")*4(%[ap]), %%ymm11\n\t" \
    #OP " " "%%ymm8, %%ymm10, %%ymm0\n\t" \
    #OP " " "%%ymm9, %%ymm10, %%ymm1\n\t" \
    "vbroadcastss " "2*(" #AS ")+(" #K ")*4(%[ap]), %%ymm10\n\t" \
    #OP " " "%%ymm8, %%ymm11, %%ymm2\n\t" \
    #OP " " "%%ymm9, %%ymm11, %%ymm3\n\t" \
    "vbroadcastss " "3*(" #AS ")+(" #K ")*4(%[ap]), %%ymm11\n\t" \
    #OP " " "%%ymm8, %%ymm10, %%ymm4\n\t" \
    #OP " " "%%ymm9, %%ymm10, %%ymm5\n\t" \
    #OP " " "%%ymm8, %%ymm11, %%ymm6\n\t" \
    #OP " " "%%ymm9, %%ymm11, %%ymm7\n\t"

static __attribute__((noinline)) void tile(const float*a,const float*b,const float*s,const float*t,float*c){
 const float *ap,*bp;long ct;
 __asm__ volatile(
          "leaq 0(%[a]), %[ap]\n\t"
          "leaq 0(%[b]), %[bp]\n\t"
          "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
          "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
          "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
          "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
          "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
          "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
          "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
          "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
          "movq $2, %[ct]\n\t"
          ".p2align 5\n\t"
          "1:\n\t"
          RANK7_STEP(0,256,256,vfmadd231ps)
          RANK7_STEP(1,256,256,vfmadd231ps)
          RANK7_STEP(2,256,256,vfmadd231ps)
          RANK7_STEP(3,256,256,vfmadd231ps)
          "addq $16, %[ap]\n\t"
          "addq $1024, %[bp]\n\t"
          "decq %[ct]\n\t"
          "jnz 1b\n\t"
          "vmovaps %%ymm0, %%ymm12\n\t"
          "vmovaps %%ymm1, %%ymm13\n\t"
          "vmovaps %%ymm2, %%ymm14\n\t"
          "vmovaps %%ymm3, %%ymm15\n\t"
          "vmovups %%ymm4, 512(%[c])\n\t"
          "vmovups %%ymm5, 544(%[c])\n\t"
          "vmovups %%ymm6, 768(%[c])\n\t"
          "vmovups %%ymm7, 800(%[c])\n\t"
          "leaq 4096(%[s]), %[ap]\n\t"
          "leaq 2048(%[t]), %[bp]\n\t"
          "movq $2, %[ct]\n\t"
          ".p2align 5\n\t"
          "1:\n\t"
          RANK7_STEP(0,128,64,vfmadd231ps)
          RANK7_STEP(1,128,64,vfmadd231ps)
          RANK7_STEP(2,128,64,vfmadd231ps)
          RANK7_STEP(3,128,64,vfmadd231ps)
          "addq $16, %[ap]\n\t"
          "addq $256, %[bp]\n\t"
          "decq %[ct]\n\t"
          "jnz 1b\n\t"
          "vmovups %%ymm0, 128(%[c])\n\t"
          "vmovups %%ymm1, 160(%[c])\n\t"
          "vmovups %%ymm2, 384(%[c])\n\t"
          "vmovups %%ymm3, 416(%[c])\n\t"
          "vmovups %%ymm4, 640(%[c])\n\t"
          "vmovups %%ymm5, 672(%[c])\n\t"
          "vmovups %%ymm6, 896(%[c])\n\t"
          "vmovups %%ymm7, 928(%[c])\n\t"
          "leaq 8192(%[s]), %[ap]\n\t"
          "leaq 4096(%[t]), %[bp]\n\t"
          "movq $2, %[ct]\n\t"
          ".p2align 5\n\t"
          "1:\n\t"
          RANK7_STEP(0,128,64,vfmadd231ps)
          RANK7_STEP(1,128,64,vfmadd231ps)
          RANK7_STEP(2,128,64,vfmadd231ps)
          RANK7_STEP(3,128,64,vfmadd231ps)
          "addq $16, %[ap]\n\t"
          "addq $256, %[bp]\n\t"
          "decq %[ct]\n\t"
          "jnz 1b\n\t"
          "vmovups %%ymm0, 8192(%[c])\n\t"
          "vmovups %%ymm1, 8224(%[c])\n\t"
          "vmovups %%ymm2, 8448(%[c])\n\t"
          "vmovups %%ymm3, 8480(%[c])\n\t"
          "vmovups %%ymm4, 8704(%[c])\n\t"
          "vmovups %%ymm5, 8736(%[c])\n\t"
          "vmovups %%ymm6, 8960(%[c])\n\t"
          "vmovups %%ymm7, 8992(%[c])\n\t"
          "leaq 0(%[s]), %[ap]\n\t"
          "leaq 0(%[t]), %[bp]\n\t"
          "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
          "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
          "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
          "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
          "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
          "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
          "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
          "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
          "movq $2, %[ct]\n\t"
          ".p2align 5\n\t"
          "1:\n\t"
          RANK7_STEP(0,128,64,vfmadd231ps)
          RANK7_STEP(1,128,64,vfmadd231ps)
          RANK7_STEP(2,128,64,vfmadd231ps)
          RANK7_STEP(3,128,64,vfmadd231ps)
          "addq $16, %[ap]\n\t"
          "addq $256, %[bp]\n\t"
          "decq %[ct]\n\t"
          "jnz 1b\n\t"
          "vaddps 8192(%[c]), %%ymm0, %%ymm8\n\t"
          "vmovups %%ymm8, 8320(%[c])\n\t"
          "vaddps 128(%[c]), %%ymm0, %%ymm0\n\t"
          "vaddps 8224(%[c]), %%ymm1, %%ymm8\n\t"
          "vmovups %%ymm8, 8352(%[c])\n\t"
          "vaddps 160(%[c]), %%ymm1, %%ymm1\n\t"
          "vaddps 8448(%[c]), %%ymm2, %%ymm8\n\t"
          "vmovups %%ymm8, 8576(%[c])\n\t"
          "vaddps 384(%[c]), %%ymm2, %%ymm2\n\t"
          "vaddps 8480(%[c]), %%ymm3, %%ymm8\n\t"
          "vmovups %%ymm8, 8608(%[c])\n\t"
          "vaddps 416(%[c]), %%ymm3, %%ymm3\n\t"
          "vaddps 8704(%[c]), %%ymm4, %%ymm8\n\t"
          "vmovups %%ymm8, 8832(%[c])\n\t"
          "vaddps 640(%[c]), %%ymm4, %%ymm4\n\t"
          "vaddps 8736(%[c]), %%ymm5, %%ymm8\n\t"
          "vmovups %%ymm8, 8864(%[c])\n\t"
          "vaddps 672(%[c]), %%ymm5, %%ymm5\n\t"
          "vaddps 8960(%[c]), %%ymm6, %%ymm8\n\t"
          "vmovups %%ymm8, 9088(%[c])\n\t"
          "vaddps 896(%[c]), %%ymm6, %%ymm6\n\t"
          "vaddps 8992(%[c]), %%ymm7, %%ymm8\n\t"
          "vmovups %%ymm8, 9120(%[c])\n\t"
          "vaddps 928(%[c]), %%ymm7, %%ymm7\n\t"
          "leaq 12288(%[s]), %[ap]\n\t"
          "leaq 2176(%[b]), %[bp]\n\t"
          "movq $2, %[ct]\n\t"
          ".p2align 5\n\t"
          "1:\n\t"
          RANK7_STEP(0,128,256,vfmadd231ps)
          RANK7_STEP(1,128,256,vfmadd231ps)
          RANK7_STEP(2,128,256,vfmadd231ps)
          RANK7_STEP(3,128,256,vfmadd231ps)
          "addq $16, %[ap]\n\t"
          "addq $1024, %[bp]\n\t"
          "decq %[ct]\n\t"
          "jnz 1b\n\t"
          "leaq 64(%[a]), %[ap]\n\t"
          "leaq 4224(%[b]), %[bp]\n\t"
          "movq $12, %[ct]\n\t"
          ".p2align 5\n\t"
          "1:\n\t"
          RANK7_STEP(0,256,256,vfmadd231ps)
          RANK7_STEP(1,256,256,vfmadd231ps)
          RANK7_STEP(2,256,256,vfmadd231ps)
          RANK7_STEP(3,256,256,vfmadd231ps)
          "addq $16, %[ap]\n\t"
          "addq $1024, %[bp]\n\t"
          "decq %[ct]\n\t"
          "jnz 1b\n\t"
          "vmovups %%ymm0, 128(%[c])\n\t"
          "vmovups %%ymm1, 160(%[c])\n\t"
          "vmovups %%ymm2, 384(%[c])\n\t"
          "vmovups %%ymm3, 416(%[c])\n\t"
          "vmovups %%ymm4, 640(%[c])\n\t"
          "vmovups %%ymm5, 672(%[c])\n\t"
          "vmovups %%ymm6, 896(%[c])\n\t"
          "vmovups %%ymm7, 928(%[c])\n\t"
          "vmovups 8192(%[c]), %%ymm0\n\t"
          "vmovups 8224(%[c]), %%ymm1\n\t"
          "vmovups 8448(%[c]), %%ymm2\n\t"
          "vmovups 8480(%[c]), %%ymm3\n\t"
          "vmovups 8704(%[c]), %%ymm4\n\t"
          "vmovups 8736(%[c]), %%ymm5\n\t"
          "vmovups 8960(%[c]), %%ymm6\n\t"
          "vmovups 8992(%[c]), %%ymm7\n\t"
          "leaq 8224(%[a]), %[ap]\n\t"
          "leaq 6144(%[t]), %[bp]\n\t"
          "movq $2, %[ct]\n\t"
          ".p2align 5\n\t"
          "1:\n\t"
          RANK7_STEP(0,256,64,vfnmadd231ps)
          RANK7_STEP(1,256,64,vfnmadd231ps)
          RANK7_STEP(2,256,64,vfnmadd231ps)
          RANK7_STEP(3,256,64,vfnmadd231ps)
          "addq $16, %[ap]\n\t"
          "addq $256, %[bp]\n\t"
          "decq %[ct]\n\t"
          "jnz 1b\n\t"
          "leaq 8256(%[a]), %[ap]\n\t"
          "leaq 4096(%[b]), %[bp]\n\t"
          "movq $12, %[ct]\n\t"
          ".p2align 5\n\t"
          "1:\n\t"
          RANK7_STEP(0,256,256,vfmadd231ps)
          RANK7_STEP(1,256,256,vfmadd231ps)
          RANK7_STEP(2,256,256,vfmadd231ps)
          RANK7_STEP(3,256,256,vfmadd231ps)
          "addq $16, %[ap]\n\t"
          "addq $1024, %[bp]\n\t"
          "decq %[ct]\n\t"
          "jnz 1b\n\t"
          "vmovups %%ymm0, 8192(%[c])\n\t"
          "vmovups %%ymm1, 8224(%[c])\n\t"
          "vmovups %%ymm2, 8448(%[c])\n\t"
          "vmovups %%ymm3, 8480(%[c])\n\t"
          "vmovups %%ymm4, 8704(%[c])\n\t"
          "vmovups %%ymm5, 8736(%[c])\n\t"
          "vmovups %%ymm6, 8960(%[c])\n\t"
          "vmovups %%ymm7, 8992(%[c])\n\t"
          "vmovaps %%ymm12, %%ymm0\n\t"
          "vmovaps %%ymm13, %%ymm1\n\t"
          "vmovaps %%ymm14, %%ymm2\n\t"
          "vmovaps %%ymm15, %%ymm3\n\t"
          "vmovups 512(%[c]), %%ymm4\n\t"
          "vmovups 544(%[c]), %%ymm5\n\t"
          "vmovups 768(%[c]), %%ymm6\n\t"
          "vmovups 800(%[c]), %%ymm7\n\t"
          "leaq 32(%[a]), %[ap]\n\t"
          "leaq 2048(%[b]), %[bp]\n\t"
          "movq $2, %[ct]\n\t"
          ".p2align 5\n\t"
          "1:\n\t"
          RANK7_STEP(0,256,256,vfmadd231ps)
          RANK7_STEP(1,256,256,vfmadd231ps)
          RANK7_STEP(2,256,256,vfmadd231ps)
          RANK7_STEP(3,256,256,vfmadd231ps)
          "addq $16, %[ap]\n\t"
          "addq $1024, %[bp]\n\t"
          "decq %[ct]\n\t"
          "jnz 1b\n\t"
          "leaq 64(%[a]), %[ap]\n\t"
          "leaq 4096(%[b]), %[bp]\n\t"
          "movq $12, %[ct]\n\t"
          ".p2align 5\n\t"
          "1:\n\t"
          RANK7_STEP(0,256,256,vfmadd231ps)
          RANK7_STEP(1,256,256,vfmadd231ps)
          RANK7_STEP(2,256,256,vfmadd231ps)
          RANK7_STEP(3,256,256,vfmadd231ps)
          "addq $16, %[ap]\n\t"
          "addq $1024, %[bp]\n\t"
          "decq %[ct]\n\t"
          "jnz 1b\n\t"
          "vmovups %%ymm0, 0(%[c])\n\t"
          "vmovups %%ymm1, 32(%[c])\n\t"
          "vmovups %%ymm2, 256(%[c])\n\t"
          "vmovups %%ymm3, 288(%[c])\n\t"
          "vmovups %%ymm4, 512(%[c])\n\t"
          "vmovups %%ymm5, 544(%[c])\n\t"
          "vmovups %%ymm6, 768(%[c])\n\t"
          "vmovups %%ymm7, 800(%[c])\n\t"
          "vmovups 8320(%[c]), %%ymm0\n\t"
          "vmovups 8352(%[c]), %%ymm1\n\t"
          "vmovups 8576(%[c]), %%ymm2\n\t"
          "vmovups 8608(%[c]), %%ymm3\n\t"
          "vmovups 8832(%[c]), %%ymm4\n\t"
          "vmovups 8864(%[c]), %%ymm5\n\t"
          "vmovups 9088(%[c]), %%ymm6\n\t"
          "vmovups 9120(%[c]), %%ymm7\n\t"
          "leaq 8256(%[a]), %[ap]\n\t"
          "leaq 4224(%[b]), %[bp]\n\t"
          "movq $12, %[ct]\n\t"
          ".p2align 5\n\t"
          "1:\n\t"
          RANK7_STEP(0,256,256,vfmadd231ps)
          RANK7_STEP(1,256,256,vfmadd231ps)
          RANK7_STEP(2,256,256,vfmadd231ps)
          RANK7_STEP(3,256,256,vfmadd231ps)
          "addq $16, %[ap]\n\t"
          "addq $1024, %[bp]\n\t"
          "decq %[ct]\n\t"
          "jnz 1b\n\t"
          "vmovups %%ymm0, 8320(%[c])\n\t"
          "vmovups %%ymm1, 8352(%[c])\n\t"
          "vmovups %%ymm2, 8576(%[c])\n\t"
          "vmovups %%ymm3, 8608(%[c])\n\t"
          "vmovups %%ymm4, 8832(%[c])\n\t"
          "vmovups %%ymm5, 8864(%[c])\n\t"
          "vmovups %%ymm6, 9088(%[c])\n\t"
          "vmovups %%ymm7, 9120(%[c])\n\t"
        : [ap] "=&r"(ap),[bp] "=&r"(bp),[ct] "=&r"(ct) : [a] "r"(a),[b] "r"(b),[s] "r"(s),[t] "r"(t),[c] "r"(c) : "cc","memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");}
#endif
void challenge_gemm(const float*a,const float*b,float*c,int m,int n,int k){
#if defined(__AVX2__) && defined(__FMA__)
 if(m==D&&n==D&&k==D){
    float amax=absmax64(a),bmax=absmax64(b);uint32_t ae,be;__builtin_memcpy(&ae,&amax,4);__builtin_memcpy(&be,&bmax,4);
    if(ae>=0x5b800000u || be>=0x5b800000u){exact64(a,b,c);return;}
    double scale=(double)amax*bmax;const double tol=0x1p-14;
    /* q=8. Sum each monomial's number of downstream rounded operations, including operand transforms, chained FMAs, quadrant reconstruction, and the ordinary tail. The direct bound uses 64*65/2. The 1.00002 factor exceeds 1/(1-140*2^-24). */
    double rank_bound=scale*(10784.0*0x1p-24*1.00002)+1e-15;
    double direct_bound=scale*(2080.0*0x1p-24*1.00002)+1e-15;
    _Alignas(64) float s[4*H*H],t[H/16][4*H*16];
    float enA[7]={0},enB[7]={0};
    pack_left_norms(a,s,enA);for(int j=0;j<H;j+=16)pack_right_norms(b+j,t[j/16],enB);
    /* Accumulation roundoff uses the measured norms of the rounded linear forms. Their input formation errors are bounded separately by their absolute input coefficients. */
    double upper[7],formation[7];const double unit=0x1p-24*1.00002;
    { double ua=__builtin_sqrt((double)enA[0])*1.00001+0x1p-58,ub=__builtin_sqrt((double)enB[0])*1.00001+0x1p-58;
       double da=0*amax*unit, db=0*bmax*unit;
       upper[0]=ua*ub; formation[0]=da*ub+db*ua+da*db; }
    { double ua=__builtin_sqrt((double)enA[1])*1.00001+0x1p-58,ub=__builtin_sqrt((double)enB[1])*1.00001+0x1p-58;
       double da=0*amax*unit, db=0*bmax*unit;
       upper[1]=ua*ub; formation[1]=da*ub+db*ua+da*db; }
    { double ua=__builtin_sqrt((double)enA[2])*1.00001+0x1p-58,ub=__builtin_sqrt((double)enB[2])*1.00001+0x1p-58;
       double da=33.94112549695429*amax*unit, db=0*bmax*unit;
       upper[2]=ua*ub; formation[2]=da*ub+db*ua+da*db; }
    { double ua=__builtin_sqrt((double)enA[3])*1.00001+0x1p-58,ub=__builtin_sqrt((double)enB[3])*1.00001+0x1p-58;
       double da=0*amax*unit, db=33.94112549695429*bmax*unit;
       upper[3]=ua*ub; formation[3]=da*ub+db*ua+da*db; }
    { double ua=__builtin_sqrt((double)enA[4])*1.00001+0x1p-58,ub=__builtin_sqrt((double)enB[4])*1.00001+0x1p-58;
       double da=5.656854249492381*amax*unit, db=5.656854249492381*bmax*unit;
       upper[4]=ua*ub; formation[4]=da*ub+db*ua+da*db; }
    { double ua=__builtin_sqrt((double)enA[5])*1.00001+0x1p-58,ub=__builtin_sqrt((double)enB[5])*1.00001+0x1p-58;
       double da=16.97056274847714*amax*unit, db=16.97056274847714*bmax*unit;
       upper[5]=ua*ub; formation[5]=da*ub+db*ua+da*db; }
    { double ua=__builtin_sqrt((double)enA[6])*1.00001+0x1p-58,ub=__builtin_sqrt((double)enB[6])*1.00001+0x1p-58;
       double da=5.656854249492381*amax*unit, db=5.656854249492381*bmax*unit;
       upper[6]=ua*ub; formation[6]=da*ub+db*ua+da*db; }
    double err0=unit*(64.0*upper[0] + 56.0*upper[1]+1176.0*scale)+formation[0]+formation[1]+1e-15;
    double err1=unit*(73.0*upper[0] + 65.0*upper[5] + 65.0*upper[4] + 56.0*upper[2]+1176.0*scale)+formation[0]+formation[5]+formation[4]+formation[2]+1e-15;
    double err2=unit*(80.0*upper[0] + 72.0*upper[5] + 64.0*upper[6] + 56.0*upper[3]+1176.0*scale)+formation[0]+formation[5]+formation[6]+formation[3]+1e-15;
    double err3=unit*(73.0*upper[0] + 65.0*upper[5] + 57.0*upper[6] + 57.0*upper[4]+1176.0*scale)+formation[0]+formation[5]+formation[6]+formation[4]+1e-15;
    double tighter=__builtin_fmax(__builtin_fmax(err0,err1),__builtin_fmax(err2,err3));
    if(tighter<rank_bound)rank_bound=tighter;
    int first=0;
    if(rank_bound>tol){
       float needed=(float)(rank_bound/tol+direct_bound)*1.000001f;
       while(first<H){
          for(int lo=first;lo<=first+H;lo+=H){
             const float* p=a+lo*64; float* dest=c+lo*64;
             tile_4x24(p,b,dest);tile_4x24(p,b+24,dest+24);tile_4x16(p,b+48,dest+48);
          }
          int found=norm_at_least(c+64*first,256,needed)||norm_at_least(c+64*(first+H),256,needed);
          first+=4;
          if(found)break;
       }
       if(first==H){
          if(direct_bound>tol && !norm_at_least(c,4096,(float)(direct_bound*((1.+tol)/tol))*1.000001f))exact64(a,b,c);
          return;
       }
    }
    for(int j=0;j<H;j+=16){
       for(int i=first;i<H;i+=R)tile(a+i*D,b+j,s+i*H,t[j/16],c+i*D+j);
    }
    return;}
#endif
 if(m<=0||n<=0)return;if(k<=0){for(size_t i=0;i<(size_t)m*n;++i)c[i]=0;return;}rectangular(a,b,c,m,n,k);
}
