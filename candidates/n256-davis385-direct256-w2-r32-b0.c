/* Direct 256x256 multiply generalizing our record 128x128 leaf across a 28-iteration depth loop, retaining four-row bias correction. Original record https://autoprize.org/api/submission?id=385. */
/* Uses Davis’s balanced 128x128 schedule credited to rpinho #155, https://autoprize.org/api/submission?id=155. Packs 28 Winograd pairs and 72 ordinary products into groups of nine rows. */
/* Paired root transforms use explicitly in-place element updates for aliased scratch and reuse the same traversal without allocating another matrix. */
/* Adapted from rpinho, AutoPrize entry 356: https://autoprize.org/api/submission?id=356
   Davis variant: integrates the Winograd row-correction scan and/or consumes the P1 tile during output reconstruction. */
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

static inline __attribute__((always_inline)) void compute_xi_4rows_k56(
    const float * restrict A, float * restrict out) {
    __m256 p01=_mm256_setzero_ps(),p23=p01;
    for(int k=0;k<112;k+=8) {
        __m256 a0=_mm256_loadu_ps(A+k),a1=_mm256_loadu_ps(A+256+k);
        __m256 a2=_mm256_loadu_ps(A+512+k),a3=_mm256_loadu_ps(A+768+k);
        p01=_mm256_fmadd_ps(_mm256_shuffle_ps(a0,a1,0x88),_mm256_shuffle_ps(a0,a1,0xDD),p01);
        p23=_mm256_fmadd_ps(_mm256_shuffle_ps(a2,a3,0x88),_mm256_shuffle_ps(a2,a3,0xDD),p23);
    }
    __m128 x=_mm_add_ps(_mm256_castps256_ps128(p01),_mm256_extractf128_ps(p01,1));
    __m128 y=_mm_add_ps(_mm256_castps256_ps128(p23),_mm256_extractf128_ps(p23,1));
    _mm_store_ps(out,_mm_add_ps(_mm_shuffle_ps(x,y,0x88),_mm_shuffle_ps(x,y,0xDD)));
}
static __attribute__((noinline)) void pack_b_and_eta_128(const float *b,float *dst,float *ne) {
    const float *bs=b+28672, *bt=b;
    __m256 lo=_mm256_setzero_ps(),hi=lo;
    for(int t=0;t<28;t++) {
        __builtin_memcpy(dst+0,bs+0,64);
        __builtin_memcpy(dst+16,bs+256,64);
        { __m256 a=_mm256_loadu_ps(bt+0),b=_mm256_loadu_ps(bt+256);
             __m256 c=_mm256_loadu_ps(bt+8),e=_mm256_loadu_ps(bt+264);
             _mm256_store_ps(dst+32,a);_mm256_store_ps(dst+40,c);
             _mm256_store_ps(dst+48,b);_mm256_store_ps(dst+56,e);
             lo=_mm256_fnmadd_ps(a,b,lo); hi=_mm256_fnmadd_ps(c,e,hi); }
        __builtin_memcpy(dst+64,bs+512,64);
        __builtin_memcpy(dst+80,bs+768,64);
        { __m256 a=_mm256_loadu_ps(bt+512),b=_mm256_loadu_ps(bt+768);
             __m256 c=_mm256_loadu_ps(bt+520),e=_mm256_loadu_ps(bt+776);
             _mm256_store_ps(dst+96,a);_mm256_store_ps(dst+104,c);
             _mm256_store_ps(dst+112,b);_mm256_store_ps(dst+120,e);
             lo=_mm256_fnmadd_ps(a,b,lo); hi=_mm256_fnmadd_ps(c,e,hi); }
        __builtin_memcpy(dst+128,bs+1024,64);
        bs+=1280;bt+=1024;dst+=144;
    }
        __builtin_memcpy(dst+0,bs+0,64);
        __builtin_memcpy(dst+16,bs+256,64);
        __builtin_memcpy(dst+32,bs+512,64);
        __builtin_memcpy(dst+48,bs+768,64);
    _mm256_store_ps(ne,lo);_mm256_store_ps(ne+8,hi);
}
#define STD128_K(oa, ob) \
            "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
            "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
            "vbroadcastss " #oa "(%[as]),      %%ymm12\n\t" \
            "vbroadcastss " #oa "+1024(%[as]),  %%ymm13\n\t" \
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
            "vbroadcastss " #oa "+2048(%[as]), %%ymm14\n\t" \
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
            "vbroadcastss " #oa "+3072(%[as]), %%ymm15\n\t" \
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
            TRK128_ROW( 1024, oa, "ymm2", "ymm3") \
            TRK128_ROW(2048, oa, "ymm4", "ymm5") \
            TRK128_ROW(3072, oa, "ymm6", "ymm7")

#define BOTH_128(sa,so,pa,po) \
            "vmovaps " #so "(%[bp]),    %%ymm8\n\t" \
            "vmovaps " #so "+32(%[bp]), %%ymm9\n\t" \
            "vbroadcastss " #sa "(%[as]),      %%ymm12\n\t" \
            "vbroadcastss " #sa "+1024(%[as]),  %%ymm13\n\t" \
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
            "vbroadcastss " #sa "+2048(%[as]), %%ymm14\n\t" \
            "vmovaps " #po "+64(%[bp]), %%ymm10\n\t" \
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
            "vbroadcastss " #sa "+3072(%[as]), %%ymm15\n\t" \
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
            TRK128_ROW( 1024, pa, "ymm2", "ymm3") \
            TRK128_ROW(2048, pa, "ymm4", "ymm5") \
            TRK128_ROW(3072, pa, "ymm6", "ymm7")


#define MIX128_CORE \
"movq $28, %[gcnt]\n\t" \
"vmovaps   0(%[ne]), %%ymm8\n\t" \
"vmovaps  32(%[ne]), %%ymm9\n\t" \
"vbroadcastss  0(%[xp]), %%ymm12\n\t" \
"vbroadcastss  4(%[xp]), %%ymm13\n\t" \
"vsubps %%ymm12, %%ymm8, %%ymm0\n\t" \
"vbroadcastss  8(%[xp]), %%ymm14\n\t" \
"vsubps %%ymm12, %%ymm9, %%ymm1\n\t" \
"vbroadcastss 12(%[xp]), %%ymm15\n\t" \
"vsubps %%ymm13, %%ymm8, %%ymm2\n\t" \
"vsubps %%ymm13, %%ymm9, %%ymm3\n\t" \
"vsubps %%ymm14, %%ymm8, %%ymm4\n\t" \
"vsubps %%ymm14, %%ymm9, %%ymm5\n\t" \
"vsubps %%ymm15, %%ymm8, %%ymm6\n\t" \
"vsubps %%ymm15, %%ymm9, %%ymm7\n\t" \
".p2align 5\n\t" \
"1:\n\t" \
STD128_K(0,0) \
BOTH_128(4,64,0,128) \
STD128_K(8,256) \
BOTH_128(12,320,8,384) \
STD128_K(16,512) \
"addq $16, %[at]\n\t" "addq $20, %[as]\n\t" "addq $576, %[bp]\n\t" \
"decq %[gcnt]\n\t" "jnz 1b\n\t" \
STD128_K(0,0) \
STD128_K(4,64) \
    STD128_K(8,128) STD128_K(12,192)
static __attribute__((noinline)) void run_bp_128_store(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    { const int jb=0;
        const float *at = A128, *as = A128 + 112;
        const float *bp = Bp + 0;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 8, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $3648, %[at]\n\t" "addq $3536, %[as]\n\t" "subq $16128, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}

#endif
void challenge_gemm(const float *restrict a,const float *restrict b,float *restrict c,int m,int n,int k) {
#if defined(__AVX2__) && defined(__FMA__)
    if(m==256 && n==256 && k==256) {
        _Alignas(64) float xi[256],eta[2][16];
        static _Thread_local _Alignas(64) float packed[2][256*16+16];
        for(int i=0;i<256;i+=4)compute_xi_4rows_k56(a+i*256,xi+i);
        for(int j=0;j<256;j+=32){
            for(int g=0;g<2;++g)pack_b_and_eta_128(b+j+g*16,packed[g],eta[g]);
            for(int i=0;i<256;i+=32) for(int g=0;g<2;++g)
                run_bp_128_store(a+i*256,packed[g],c+i*256+j+g*16,256,xi+i,eta[g]);
        }
        return;
    }
#endif
    gemm_fallback(a,b,c,m,n,k);
}
