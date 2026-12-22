/* Start with conventional four-row output stripes until their measured norm certifies the error bound for the remaining Winograd rows. Every output element is computed once. */
/* Preserve a normwise error target using a conservative Winograd absolute rounding-error bound and a conventional FMA fallback for unbalanced or cancelling inputs. The maximum of a linear factor is at most |A|_max+|B|_max. Each of P pairs also contributes a row and a column correction. */
/* Cinna Davis. The low-column Winograd path shares both scalar broadcasts with a right-column ordinary product; the right-column path needs no row or column correction. */
/* Uses 14 paired depth products and 36 direct outer products, scheduled in a SSPSSPS cycle. S denotes a direct multiply. P denotes a Winograd pair. */
/* Extends kosters, AutoPrize #251, https://autoprize.org/api/submission?id=251. Davis version: striped correction reduction and unrolled packed-panel construction, advance-load paired B vectors during ordinary multiply. */
#include <stddef.h>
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

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

/* Maximum FP32 row and column squared norms, including a conservative allowance for their summation error below. */
static float energy64(const float *p,int column){
    __m256 highest=_mm256_setzero_ps();
    if(column){
       for(int j=0;j<64;j+=32){
          __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
          for(int k=0;k<64;++k){const float *v=p+64*k+j;
              __m256 x0=_mm256_loadu_ps(v),x1=_mm256_loadu_ps(v+8),x2=_mm256_loadu_ps(v+16),x3=_mm256_loadu_ps(v+24);
              s0=_mm256_fmadd_ps(x0,x0,s0);s1=_mm256_fmadd_ps(x1,x1,s1);
              s2=_mm256_fmadd_ps(x2,x2,s2);s3=_mm256_fmadd_ps(x3,x3,s3);}
          highest=_mm256_max_ps(highest,_mm256_max_ps(_mm256_max_ps(s0,s1),_mm256_max_ps(s2,s3)));
       }
    }else{
       for(int r=0;r<64;r+=4){
          __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
          for(int k=0;k<64;k+=8){const float *v=p+64*r+k;
              __m256 x0=_mm256_loadu_ps(v),x1=_mm256_loadu_ps(v+64),x2=_mm256_loadu_ps(v+128),x3=_mm256_loadu_ps(v+192);
              s0=_mm256_fmadd_ps(x0,x0,s0);s1=_mm256_fmadd_ps(x1,x1,s1);
              s2=_mm256_fmadd_ps(x2,x2,s2);s3=_mm256_fmadd_ps(x3,x3,s3);}
          __m256 t=_mm256_hadd_ps(_mm256_hadd_ps(s0,s1),_mm256_hadd_ps(s2,s3));
          __m128 sums=_mm_add_ps(_mm256_castps256_ps128(t),_mm256_extractf128_ps(t,1));
          highest=_mm256_max_ps(highest,_mm256_insertf128_ps(_mm256_castps128_ps256(sums),sums,1));
       }
    }
    __m128 v=_mm_max_ps(_mm256_castps256_ps128(highest),_mm256_extractf128_ps(highest,1));
    v=_mm_max_ps(v,_mm_shuffle_ps(v,v,0x4e));v=_mm_max_ps(v,_mm_shuffle_ps(v,v,0xb1));return _mm_cvtss_f32(v);
}
/* One sufficiently large component lower bounds the norm of the complete output. */
static inline int norm_at_least(const float *c, int count, float threshold){
    const __m256 t=_mm256_set1_ps(threshold),mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for(int i=0;i<count;i+=32){
        __m256 m=_mm256_max_ps(_mm256_max_ps(_mm256_and_ps(mask,_mm256_loadu_ps(c+i)),_mm256_and_ps(mask,_mm256_loadu_ps(c+i+8))),
                               _mm256_max_ps(_mm256_and_ps(mask,_mm256_loadu_ps(c+i+16)),_mm256_and_ps(mask,_mm256_loadu_ps(c+i+24))));
        if(_mm256_movemask_ps(_mm256_cmp_ps(m,t,_CMP_GE_OQ)))return 1;
    }
    return 0;
}
static float Bp64[64 * 16] __attribute__((aligned(64)));
static float xi64[64] __attribute__((aligned(64)));
static float neg_eta64[16] __attribute__((aligned(64)));

static inline __attribute__((always_inline)) void compute_xi_4rows_k28(
    const float * restrict A, float * restrict out) {
    __m256 p01=_mm256_setzero_ps(),p23=p01;
    for(int k=0;k<24;k+=8) {
        __m256 a0=_mm256_loadu_ps(A+k),a1=_mm256_loadu_ps(A+64+k);
        __m256 a2=_mm256_loadu_ps(A+128+k),a3=_mm256_loadu_ps(A+192+k);
        p01=_mm256_fmadd_ps(_mm256_shuffle_ps(a0,a1,0x88),_mm256_shuffle_ps(a0,a1,0xDD),p01);
        p23=_mm256_fmadd_ps(_mm256_shuffle_ps(a2,a3,0x88),_mm256_shuffle_ps(a2,a3,0xDD),p23);
    }
    __m128 x=_mm_add_ps(_mm256_castps256_ps128(p01),_mm256_extractf128_ps(p01,1));
    __m128 y=_mm_add_ps(_mm256_castps256_ps128(p23),_mm256_extractf128_ps(p23,1));
    _mm_store_ps(out,_mm_add_ps(_mm_shuffle_ps(x,y,0x88),_mm_shuffle_ps(x,y,0xDD)));
    for(int r=0;r<4;++r) for(int k=24;k<28;k+=2)out[r]+=A[r*64+k]*A[r*64+k+1];
}
static __attribute__((noinline)) void pack_b_and_eta_64(const float *b) {
    const float *bs=b+1792, *bt=b;float *dst=Bp64;
    __m256 lo=_mm256_setzero_ps(),hi=lo;
    for(int t=0;t<7;t++) {
        __builtin_memcpy(dst+0,bs+0,64);
        __builtin_memcpy(dst+16,bs+64,64);
        { __m256 a=_mm256_loadu_ps(bt+0),b=_mm256_loadu_ps(bt+64);
             __m256 c=_mm256_loadu_ps(bt+8),e=_mm256_loadu_ps(bt+72);
             _mm256_store_ps(dst+32,a);_mm256_store_ps(dst+40,c);
             _mm256_store_ps(dst+48,b);_mm256_store_ps(dst+56,e);
             lo=_mm256_fnmadd_ps(a,b,lo);  }
        __builtin_memcpy(dst+64,bs+128,64);
        __builtin_memcpy(dst+80,bs+192,64);
        { __m256 a=_mm256_loadu_ps(bt+128),b=_mm256_loadu_ps(bt+192);
             __m256 c=_mm256_loadu_ps(bt+136),e=_mm256_loadu_ps(bt+200);
             _mm256_store_ps(dst+96,a);_mm256_store_ps(dst+104,c);
             _mm256_store_ps(dst+112,b);_mm256_store_ps(dst+120,e);
             lo=_mm256_fnmadd_ps(a,b,lo);  }
        __builtin_memcpy(dst+128,bs+256,64);
        bs+=320;bt+=256;dst+=144;
    }
        __builtin_memcpy(dst+0,bs+0,64);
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
    "vfmadd231ps %%ymm9, %%ymm12, %%" c1 "\n\t" \
    "vaddps %%ymm8, %%ymm13, %%ymm15\n\t" \
    "vfmadd231ps %%ymm11, %%ymm13, %%" c1 "\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t"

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
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C, int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 64) | (N ^ 64) | (K ^ 64)) == 0, 1)) {
        float aa=energy64(A,0),bb=energy64(B,1);
        unsigned ub,ua;__builtin_memcpy(&ub,&bb,4);__builtin_memcpy(&ua,&aa,4);
        if(ua>=0x74800000u||ub>=0x74800000u||ua<0x14800000u||ub<0x14800000u||
           aa>64*bb||bb>64*aa){product64(A,B,C);return;}
        /* Cauchy-Schwarz bounds the ordinary dot products by sqrt(aa*bb).
           Twice each sum of absolute paired self-products is at most its squared norm. */
        double bound=4.061e-6*1.5*((double)aa+bb);
        const double tolerance=0x1p-14;
        int first=0;
        if(bound>tolerance){
           const float needed=(float)(bound*(1.0+tolerance)/tolerance)*1.000001f;
           do {
              const float *ra=A+64*first;float *rc=C+64*first;
              for(int i=0;i<4;i+=4){
                  tile_4x24(ra+64*i,B,rc+64*i);tile_4x24(ra+64*i,B+24,rc+64*i+24);
                  tile_4x16(ra+64*i,B+48,rc+64*i+48);
              }
              first+=4;
              if(first==64)return;
              if(norm_at_least(rc,256,needed))break;
           }while(1);
        }
        for (int i = first; i < 64; i += 4) compute_xi_4rows_k28(A + i * 64, xi64 + i);

        #pragma GCC unroll 1
        for (int jc = 0; jc < 64; jc += 16) {
            pack_b_and_eta_64(B + jc);
            const float *at = A+64*first, *as = at + 28, *bp = Bp64, *xp = xi64+first;
            float *cp = C+64*first+jc;
            ptrdiff_t icnt = (64-first)/4, gcnt = 0;
            __asm__ __volatile__ (
                ".p2align 5\n\t" "2:\n\t"
                "vmovaps   0(%[ne]), %%ymm8\n\t"  "vmovaps  32(%[ne]), %%ymm9\n\t"
                "vbroadcastss 0(%[xp]), %%ymm12\n\t"
                "vsubps %%ymm12, %%ymm8, %%ymm0\n\t"
                "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
                "vbroadcastss 4(%[xp]), %%ymm12\n\t"
                "vsubps %%ymm12, %%ymm8, %%ymm2\n\t"
                "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
                "vbroadcastss 8(%[xp]), %%ymm12\n\t"
                "vsubps %%ymm12, %%ymm8, %%ymm4\n\t"
                "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
                "vbroadcastss 12(%[xp]), %%ymm12\n\t"
                "vsubps %%ymm12, %%ymm8, %%ymm6\n\t"
                "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
                "movq $7, %[gcnt]\n\t"
                ".p2align 5\n\t" "1:\n\t"
                STD64_K(0,0)
                BOTH_64(4,64,0,128)
                STD64_K(8,256)
                BOTH_64(12,320,8,384)
                STD64_K(16,512)
                "addq $16, %[at]\n\t" "addq $20, %[as]\n\t" "addq $576, %[bp]\n\t"
                "decq %[gcnt]\n\t" "jnz 1b\n\t"
                STD64_K(0,0)
                "vmovups %%ymm0,   0(%[cp])\n\t" "vmovups %%ymm1,  32(%[cp])\n\t"
                "vmovups %%ymm2, 256(%[cp])\n\t" "vmovups %%ymm3, 288(%[cp])\n\t"
                "vmovups %%ymm4, 512(%[cp])\n\t" "vmovups %%ymm5, 544(%[cp])\n\t"
                "vmovups %%ymm6, 768(%[cp])\n\t" "vmovups %%ymm7, 800(%[cp])\n\t"
                "addq $912, %[at]\n\t" "addq $884, %[as]\n\t" "subq $4032, %[bp]\n\t"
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
    if(M<=0||N<=0)return;
    if(K<=0){for(size_t i=0;i<(size_t)M*N;i++)C[i]=0;return;}
    gemm_fallback(A, B, C, M, N, K);
}
