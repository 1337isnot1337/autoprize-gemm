/* Extends kosters, AutoPrize submission 251, https://autoprize.org/api/submission?id=251. Cinna Davis: single-pass interleaved depth triples, SIMD masked-blend row reductions and two-chain column corrections. */
#include <stddef.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

static float xi64[64] __attribute__((aligned(64)));
static float neg_eta64[16] __attribute__((aligned(64)));


static inline void compute_xi_4rows_k42(const float *A,float *out) {
    for(int i=0;i<4;++i) {
        const float *a=A+i*64;
        __m256 accum=_mm256_setzero_ps();
        for(int t=0;t<2;++t) {
            const float *v=a+24*t;
            __m256 x=_mm256_blend_ps(_mm256_loadu_ps(v+1),_mm256_loadu_ps(v+9),0x92);
            __m256 y=_mm256_blend_ps(_mm256_loadu_ps(v+2),_mm256_loadu_ps(v+10),0x92);
            // The last two lanes selected from this range are offsets 2 and 5.
            // Masked loads make each source valid even at a row boundary.
            __m256i mask=_mm256_set_epi32(0,0,-1,0,0,-1,0,0);
            x=_mm256_blend_ps(x,_mm256_maskload_ps(v+17,mask),0x24);
            y=_mm256_blend_ps(y,_mm256_maskload_ps(v+18,mask),0x24);
            accum=_mm256_fmadd_ps(x,y,accum);
        }
        __m128 z=_mm_add_ps(_mm256_castps256_ps128(accum),_mm256_extractf128_ps(accum,1));
        z=_mm_add_ps(z,_mm_movehl_ps(z,z));
        float sum=_mm_cvtss_f32(_mm_add_ss(z,_mm_shuffle_ps(z,z,0x55)));
        for(int t=16;t<21;++t) sum+=a[3*t+1]*a[3*t+2];
        out[i]=sum;
    }
}

static __attribute__((noinline)) void pack_b_and_eta_64(const float *b) {
    __m256 e0=_mm256_setzero_ps(),e1=e0,f0=e0,f1=e0;
    for(int t=0;t<21;t++) {
        const float *x=b+(3*t+1)*64,*y=x+64;
        __m256 u=_mm256_loadu_ps(x),v=_mm256_loadu_ps(y);
        __m256 h=_mm256_loadu_ps(x+8),j=_mm256_loadu_ps(y+8);
        if(t&1) { f0=_mm256_fnmadd_ps(u,v,f0); f1=_mm256_fnmadd_ps(h,j,f1); }
        else { e0=_mm256_fnmadd_ps(u,v,e0); e1=_mm256_fnmadd_ps(h,j,e1); }
    }
    _mm256_store_ps(neg_eta64,_mm256_add_ps(e0,f0));
    _mm256_store_ps(neg_eta64+8,_mm256_add_ps(e1,f1));
}

#define STD64_K(oa, ob) \
    "vmovups " #ob "*4(%[bp]),    %%ymm8\n\t" \
    "vmovups " #ob "*4+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #oa "*3(%[as]),     %%ymm12\n\t" \
    "vbroadcastss " #oa "*3+256(%[as]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #oa "*3+512(%[as]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #oa "*3+768(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"

#define TRK64_ROW(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "*3/2+4(%[at]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "*3/2+8(%[at]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define TRK64_PAIR(oa, ob) \
    "vmovups " #ob "*4(%[bp]),    %%ymm8\n\t" \
    "vmovups " #ob "*4+32(%[bp]), %%ymm9\n\t" \
    "vmovups " #ob "*4+256(%[bp]), %%ymm10\n\t" \
    "vmovups " #ob "*4+288(%[bp]), %%ymm11\n\t" \
    TRK64_ROW(  0, oa, "ymm0", "ymm1") \
    TRK64_ROW(256, oa, "ymm2", "ymm3") \
    TRK64_ROW(512, oa, "ymm4", "ymm5") \
    TRK64_ROW(768, oa, "ymm6", "ymm7")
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
        for (int i = 0; i < 64; i += 4) compute_xi_4rows_k42(A + i * 64, xi64 + i);

        #pragma GCC unroll 1
        for (int jc = 0; jc < 64; jc += 16) {
            pack_b_and_eta_64(B + jc);
            const float *at = A, *as = A, *bp = B + jc, *xp = xi64;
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
                "movq $5, %[gcnt]\n\t"
                ".p2align 5\n\t" "1:\n\t"
                STD64_K( 0,   0) TRK64_PAIR( 0,  64) STD64_K( 4, 192) TRK64_PAIR( 8, 256)
                STD64_K( 8, 384) TRK64_PAIR(16, 448) STD64_K(12, 576) TRK64_PAIR(24, 640)
                "addq $48, %[at]\n\t" "addq $48, %[as]\n\t" "addq $3072, %[bp]\n\t"
                "decq %[gcnt]\n\t" "jnz 1b\n\t"
                STD64_K(0, 0) TRK64_PAIR(0, 64) STD64_K(4, 192)
                "vmovups %%ymm0,   0(%[cp])\n\t" "vmovups %%ymm1,  32(%[cp])\n\t"
                "vmovups %%ymm2, 256(%[cp])\n\t" "vmovups %%ymm3, 288(%[cp])\n\t"
                "vmovups %%ymm4, 512(%[cp])\n\t" "vmovups %%ymm5, 544(%[cp])\n\t"
                "vmovups %%ymm6, 768(%[cp])\n\t" "vmovups %%ymm7, 800(%[cp])\n\t"
                "addq $784, %[at]\n\t" "addq $784, %[as]\n\t" "subq $15360, %[bp]\n\t"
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
