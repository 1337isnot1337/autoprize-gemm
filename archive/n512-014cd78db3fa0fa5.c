/* Adapted from kosters, AutoPrize entry 297: https://autoprize.org/api/submission?id=297
   Three-band paired depth layout, fused row transforms and contiguous vector corrections. */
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

#define BP_STRIDE (128 * 16 + 16)

static struct {
    float StageA[2][256*256+16]; float StageB[2][256*256+16];
    float Xb0[256 * 256];       float p00[16];
    float Yb0[256 * 256];       float p01[16];
    float Xb1[128 * 128];       float p0[16];
    float Yb1[8 * BP_STRIDE];   float p1[16];
    float Bp128[8 * BP_STRIDE]; float p2[16];
    float Acopy[128 * 128];     float p3[16];
    float xi[128];              float p4[16];
    float neg_eta[128];
} ws __attribute__((aligned(64)));

#define STD128_K(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #oa "(%[a]),      %%ymm12\n\t" \
    "vbroadcastss " #oa "+512(%[a]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #oa "+1024(%[a]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #oa "+1536(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"

#define TRK128_ROW(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[a]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+128(%[a]), %%ymm13\n\t" \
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

#define MIX128_CORE \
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
    STD128_K(0,-128) TRK128_PAIR(256,-64) \
    STD128_K(4,64) TRK128_PAIR(260,128) \
    STD128_K(8,256) TRK128_PAIR(264,320) \
    STD128_K(12,448) TRK128_PAIR(268,512) \
    "addq $16, %[a]\n\t" \
    "addq $768, %[bp]\n\t" \
    "decq %[gcnt]\n\t" \
    "jnz 1b\n\t" \
    STD128_K(0,-128) \
    STD128_K(4,-64) \
    STD128_K(8,0) \
    STD128_K(12,64) \
    STD128_K(16,128) \
    STD128_K(20,192) \
    STD128_K(24,256) \
    STD128_K(28,320) \
    STD128_K(32,384) \
    STD128_K(36,448) \
    STD128_K(40,512) \
    STD128_K(44,576) \
    STD128_K(48,640) \
    STD128_K(52,704) \
    STD128_K(56,768) \
    STD128_K(60,832) \
    STD128_K(64,896) \
    STD128_K(68,960) \
    STD128_K(72,1024) \
    STD128_K(76,1088) \
    STD128_K(80,1152) \
    STD128_K(84,1216) \
    STD128_K(88,1280) \
    STD128_K(92,1344) \
    STD128_K(96,1408) \
    STD128_K(100,1472) \
    STD128_K(104,1536) \
    STD128_K(108,1600) \
    STD128_K(112,1664) \
    STD128_K(116,1728) \
    STD128_K(120,1792) \
    STD128_K(124,1856)

static __attribute__((noinline)) void run_bp_128_store(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *bp_col = Bp + jb * BP_STRIDE;
        const float *ne = neg_eta + jb * 16;
        float *Ccol = C + jb * 16;
        #pragma GCC unroll 1
        for (int i = 0; i < 128; i += 4) {
            const float *a = A128 + i * 128;
            const float *bp = bp_col + 32;
            const float *xp = xi + i;
            float *cp = Ccol + (size_t)i * ldc;
            ptrdiff_t gcnt = 8;
            __asm__ __volatile__ (
                MIX128_CORE
                "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t"
                : [a] "+r"(a), [bp] "+r"(bp), [cp] "+r"(cp), [gcnt] "+r"(gcnt)
                : [ldc] "r"(ldc_b), [xp] "r"(xp), [ne] "r"(ne)
                : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
            );
        }
    }
}

static __attribute__((noinline)) void recover_tiles_128(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc, float *restrict save,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *bp_col = Bp + jb * BP_STRIDE;
        const float *ne = neg_eta + jb * 16;
        float *Ccol = C + jb * 16;
        #pragma GCC unroll 1
        for (int i = 0; i < 128; i += 4) {
            const float *a = A128 + i * 128;
            const float *bp = bp_col + 32;
            const float *xp = xi + i;
            float *cp = Ccol + (size_t)i * ldc;
            ptrdiff_t gcnt = 8;
            float *dp=cp+128*ldc; float *sp=save+i*128+jb*16;
            __asm__ __volatile__ (
                MIX128_CORE
                "vmovups %%ymm0, 0(%[sp])\n\t"
                "vaddps 512(%[cp]), %%ymm0, %%ymm8\n\t"
                "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 512(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 0(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[cp])\n\t"
                "vmovups %%ymm1, 32(%[sp])\n\t"
                "vaddps 544(%[cp]), %%ymm1, %%ymm8\n\t"
                "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 544(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 32(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[cp])\n\t"
                "addq %[ldc], %[cp]\n\t"
                "addq %[ldc], %[dp]\n\t"
                "vmovups %%ymm2, 512(%[sp])\n\t"
                "vaddps 512(%[cp]), %%ymm2, %%ymm8\n\t"
                "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 512(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 0(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[cp])\n\t"
                "vmovups %%ymm3, 544(%[sp])\n\t"
                "vaddps 544(%[cp]), %%ymm3, %%ymm8\n\t"
                "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 544(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 32(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[cp])\n\t"
                "addq %[ldc], %[cp]\n\t"
                "addq %[ldc], %[dp]\n\t"
                "vmovups %%ymm4, 1024(%[sp])\n\t"
                "vaddps 512(%[cp]), %%ymm4, %%ymm8\n\t"
                "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 512(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 0(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[cp])\n\t"
                "vmovups %%ymm5, 1056(%[sp])\n\t"
                "vaddps 544(%[cp]), %%ymm5, %%ymm8\n\t"
                "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 544(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 32(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[cp])\n\t"
                "addq %[ldc], %[cp]\n\t"
                "addq %[ldc], %[dp]\n\t"
                "vmovups %%ymm6, 1536(%[sp])\n\t"
                "vaddps 512(%[cp]), %%ymm6, %%ymm8\n\t"
                "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 512(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 0(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 512(%[cp])\n\t"
                "vmovups %%ymm7, 1568(%[sp])\n\t"
                "vaddps 544(%[cp]), %%ymm7, %%ymm8\n\t"
                "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
                "vmovups 544(%[dp]), %%ymm10\n\t"
                "vmovups %%ymm9, 32(%[dp])\n\t"
                "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[dp])\n\t"
                "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
                "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
                "vmovups %%ymm11, 544(%[cp])\n\t"

                 : [dp] "+&r"(dp), [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [gcnt] "+&r"(gcnt)
                : [sp] "r"(sp), [ldc] "r"(ldc_b), [xp] "r"(xp), [ne] "r"(ne)
                : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
            );
        }
    }
}

static __attribute__((noinline)) void run_bp_128_sub(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *bp_col = Bp + jb * BP_STRIDE;
        const float *ne = neg_eta + jb * 16;
        float *Ccol = C + jb * 16;
        #pragma GCC unroll 1
        for (int i = 0; i < 128; i += 4) {
            const float *a = A128 + i * 128;
            const float *bp = bp_col + 32;
            const float *xp = xi + i;
            float *cp = Ccol + (size_t)i * ldc;
            ptrdiff_t gcnt = 8;
            __asm__ __volatile__ (
                MIX128_CORE
                "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t"
                "vsubps %%ymm0, %%ymm8, %%ymm0\n\t" "vsubps %%ymm1, %%ymm9, %%ymm1\n\t"
                "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t"
                "vsubps %%ymm2, %%ymm8, %%ymm2\n\t" "vsubps %%ymm3, %%ymm9, %%ymm3\n\t"
                "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t"
                "vsubps %%ymm4, %%ymm8, %%ymm4\n\t" "vsubps %%ymm5, %%ymm9, %%ymm5\n\t"
                "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t"
                "vsubps %%ymm6, %%ymm8, %%ymm6\n\t" "vsubps %%ymm7, %%ymm9, %%ymm7\n\t"
                "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t"
                : [a] "+r"(a), [bp] "+r"(bp), [cp] "+r"(cp), [gcnt] "+r"(gcnt)
                : [ldc] "r"(ldc_b), [xp] "r"(xp), [ne] "r"(ne)
                : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
            );
        }
    }
}

static __attribute__((noinline)) void run_bp_128_addx(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta, const float * restrict X128)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *bp_col = Bp + jb * BP_STRIDE;
        const float *ne = neg_eta + jb * 16;
        float *Ccol = C + jb * 16;
        const float *Xcol = X128 + jb * 16;
        #pragma GCC unroll 1
        for (int i = 0; i < 128; i += 4) {
            const float *a = A128 + i * 128;
            const float *bp = bp_col + 32;
            const float *xp = xi + i;
            float *cp = Ccol + (size_t)i * ldc;
            const float *xsrc = Xcol + i * 128;
            ptrdiff_t gcnt = 8;
            __asm__ __volatile__ (
                MIX128_CORE
                "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
                "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vaddps  512(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  544(%[x]), %%ymm3, %%ymm3\n\t"
                "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vaddps 1024(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 1056(%[x]), %%ymm5, %%ymm5\n\t"
                "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
                "vaddps 1536(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 1568(%[x]), %%ymm7, %%ymm7\n\t"
                "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t"
                : [a] "+r"(a), [bp] "+r"(bp), [cp] "+r"(cp), [gcnt] "+r"(gcnt)
                : [ldc] "r"(ldc_b), [xp] "r"(xp), [ne] "r"(ne), [x] "r"(xsrc)
                : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
            );
        }
    }
}

#undef STD128_K
#undef TRK128_ROW
#undef TRK128_PAIR
#undef MIX128_CORE

static __attribute__((noinline)) void copy_A_128_xi(const float *X,int ldx,float *dst,float *xi) {
    for(int i=0;i<128;++i) {
        const float *x=X+i*ldx; float *d=dst+i*128;
        __m256 acc=_mm256_setzero_ps();
        for(int k=0;k<32;k+=8) {
            __m256 lo=_mm256_loadu_ps(x+k+64),hi=_mm256_loadu_ps(x+k+96),reg=_mm256_loadu_ps(x+k);
            _mm256_store_ps(d+k+64,lo); _mm256_store_ps(d+k+96,hi); _mm256_store_ps(d+k,reg);
            acc=_mm256_fmadd_ps(lo,hi,acc);
        }
        for(int k=32;k<64;k+=8) _mm256_store_ps(d+k,_mm256_loadu_ps(x+k));
        __m128 z=_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1));
        z=_mm_add_ps(z,_mm_movehl_ps(z,z)); xi[i]=_mm_cvtss_f32(_mm_add_ss(z,_mm_shuffle_ps(z,z,0x55)));
    }
}
static __attribute__((noinline)) void mat_add_128_xi(const float *X,int ldx,const float *Y,int ldy,float *dst,float *xi) {
    for(int i=0;i<128;++i) {
        const float *x=X+i*ldx; float *d=dst+i*128;
        const float *y=Y+i*ldy;
        __m256 acc=_mm256_setzero_ps();
        for(int k=0;k<32;k+=8) {
            __m256 lo=_mm256_add_ps(_mm256_loadu_ps(x+k+64),_mm256_loadu_ps(y+k+64)),hi=_mm256_add_ps(_mm256_loadu_ps(x+k+96),_mm256_loadu_ps(y+k+96)),reg=_mm256_add_ps(_mm256_loadu_ps(x+k),_mm256_loadu_ps(y+k));
            _mm256_store_ps(d+k+64,lo); _mm256_store_ps(d+k+96,hi); _mm256_store_ps(d+k,reg);
            acc=_mm256_fmadd_ps(lo,hi,acc);
        }
        for(int k=32;k<64;k+=8) _mm256_store_ps(d+k,_mm256_add_ps(_mm256_loadu_ps(x+k),_mm256_loadu_ps(y+k)));
        __m128 z=_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1));
        z=_mm_add_ps(z,_mm_movehl_ps(z,z)); xi[i]=_mm_cvtss_f32(_mm_add_ss(z,_mm_shuffle_ps(z,z,0x55)));
    }
}
static __attribute__((noinline)) void mat_sub_128_xi(const float *X,int ldx,const float *Y,int ldy,float *dst,float *xi) {
    for(int i=0;i<128;++i) {
        const float *x=X+i*ldx; float *d=dst+i*128;
        const float *y=Y+i*ldy;
        __m256 acc=_mm256_setzero_ps();
        for(int k=0;k<32;k+=8) {
            __m256 lo=_mm256_sub_ps(_mm256_loadu_ps(x+k+64),_mm256_loadu_ps(y+k+64)),hi=_mm256_sub_ps(_mm256_loadu_ps(x+k+96),_mm256_loadu_ps(y+k+96)),reg=_mm256_sub_ps(_mm256_loadu_ps(x+k),_mm256_loadu_ps(y+k));
            _mm256_store_ps(d+k+64,lo); _mm256_store_ps(d+k+96,hi); _mm256_store_ps(d+k,reg);
            acc=_mm256_fmadd_ps(lo,hi,acc);
        }
        for(int k=32;k<64;k+=8) _mm256_store_ps(d+k,_mm256_sub_ps(_mm256_loadu_ps(x+k),_mm256_loadu_ps(y+k)));
        __m128 z=_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1));
        z=_mm_add_ps(z,_mm_movehl_ps(z,z)); xi[i]=_mm_cvtss_f32(_mm_add_ss(z,_mm_shuffle_ps(z,z,0x55)));
    }
}
static __attribute__((noinline)) void pack_B_128_eta(const float *X,int ldx,float *Bp,float *neg_eta) {
    for(int j=0;j<128;j+=16) {
        float *dst=Bp+j/16*BP_STRIDE; __m256 e[2]={_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(int k=0;k<32;++k,dst+=48) for(int t=0;t<16;t+=8){
            __m256 reg=_mm256_loadu_ps(X+(k)*ldx+j+t),lo=_mm256_loadu_ps(X+(k+64)*ldx+j+t),hi=_mm256_loadu_ps(X+(k+96)*ldx+j+t);
            _mm256_store_ps(dst+t,reg);_mm256_store_ps(dst+16+t,lo);_mm256_store_ps(dst+32+t,hi);
            e[t/8]=_mm256_fmadd_ps(lo,hi,e[t/8]);
        }
        for(int k=32;k<64;++k,dst+=16) for(int t=0;t<16;t+=8) {
            __m256 reg=_mm256_loadu_ps(X+(k)*ldx+j+t); _mm256_store_ps(dst+t,reg);
        }
        for(int t=0;t<16;t+=8) _mm256_store_ps(neg_eta+j+t,_mm256_sub_ps(_mm256_setzero_ps(),e[t/8]));
    }
}
static __attribute__((noinline)) void sub_packB_128_eta(const float *X,int ldx,const float *Y,int ldy,float *Bp,float *neg_eta) {
    for(int j=0;j<128;j+=16) {
        float *dst=Bp+j/16*BP_STRIDE; __m256 e[2]={_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(int k=0;k<32;++k,dst+=48) for(int t=0;t<16;t+=8){
            __m256 reg=_mm256_sub_ps(_mm256_loadu_ps(X+(k)*ldx+j+t),_mm256_loadu_ps(Y+(k)*ldy+j+t)),lo=_mm256_sub_ps(_mm256_loadu_ps(X+(k+64)*ldx+j+t),_mm256_loadu_ps(Y+(k+64)*ldy+j+t)),hi=_mm256_sub_ps(_mm256_loadu_ps(X+(k+96)*ldx+j+t),_mm256_loadu_ps(Y+(k+96)*ldy+j+t));
            _mm256_store_ps(dst+t,reg);_mm256_store_ps(dst+16+t,lo);_mm256_store_ps(dst+32+t,hi);
            e[t/8]=_mm256_fmadd_ps(lo,hi,e[t/8]);
        }
        for(int k=32;k<64;++k,dst+=16) for(int t=0;t<16;t+=8) {
            __m256 reg=_mm256_sub_ps(_mm256_loadu_ps(X+(k)*ldx+j+t),_mm256_loadu_ps(Y+(k)*ldy+j+t)); _mm256_store_ps(dst+t,reg);
        }
        for(int t=0;t<16;t+=8) _mm256_store_ps(neg_eta+j+t,_mm256_sub_ps(_mm256_setzero_ps(),e[t/8]));
    }
}
static __attribute__((noinline)) void sub_row_minus_packed_128_eta(const float *X,int ldx,float *Bp,float *neg_eta) {
    for(int j=0;j<128;j+=16) {
        float *dst=Bp+j/16*BP_STRIDE; __m256 e[2]={_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(int k=0;k<32;++k,dst+=48) for(int t=0;t<16;t+=8){
            __m256 reg=_mm256_sub_ps(_mm256_loadu_ps(X+(k)*ldx+j+t),_mm256_load_ps(dst+0+t)),lo=_mm256_sub_ps(_mm256_loadu_ps(X+(k+64)*ldx+j+t),_mm256_load_ps(dst+16+t)),hi=_mm256_sub_ps(_mm256_loadu_ps(X+(k+96)*ldx+j+t),_mm256_load_ps(dst+32+t));
            _mm256_store_ps(dst+t,reg);_mm256_store_ps(dst+16+t,lo);_mm256_store_ps(dst+32+t,hi);
            e[t/8]=_mm256_fmadd_ps(lo,hi,e[t/8]);
        }
        for(int k=32;k<64;++k,dst+=16) for(int t=0;t<16;t+=8) {
            __m256 reg=_mm256_sub_ps(_mm256_loadu_ps(X+(k)*ldx+j+t),_mm256_load_ps(dst+0+t)); _mm256_store_ps(dst+t,reg);
        }
        for(int t=0;t<16;t+=8) _mm256_store_ps(neg_eta+j+t,_mm256_sub_ps(_mm256_setzero_ps(),e[t/8]));
    }
}
static __attribute__((noinline)) void sub_packed_minus_row_128_eta(float *Bp,const float *Y,int ldy,float *neg_eta) {
    for(int j=0;j<128;j+=16) {
        float *dst=Bp+j/16*BP_STRIDE; __m256 e[2]={_mm256_setzero_ps(),_mm256_setzero_ps()};
        for(int k=0;k<32;++k,dst+=48) for(int t=0;t<16;t+=8){
            __m256 reg=_mm256_sub_ps(_mm256_load_ps(dst+0+t),_mm256_loadu_ps(Y+(k)*ldy+j+t)),lo=_mm256_sub_ps(_mm256_load_ps(dst+16+t),_mm256_loadu_ps(Y+(k+64)*ldy+j+t)),hi=_mm256_sub_ps(_mm256_load_ps(dst+32+t),_mm256_loadu_ps(Y+(k+96)*ldy+j+t));
            _mm256_store_ps(dst+t,reg);_mm256_store_ps(dst+16+t,lo);_mm256_store_ps(dst+32+t,hi);
            e[t/8]=_mm256_fmadd_ps(lo,hi,e[t/8]);
        }
        for(int k=32;k<64;++k,dst+=16) for(int t=0;t<16;t+=8) {
            __m256 reg=_mm256_sub_ps(_mm256_load_ps(dst+0+t),_mm256_loadu_ps(Y+(k)*ldy+j+t)); _mm256_store_ps(dst+t,reg);
        }
        for(int t=0;t<16;t+=8) _mm256_store_ps(neg_eta+j+t,_mm256_sub_ps(_mm256_setzero_ps(),e[t/8]));
    }
}
static __attribute__((noinline)) void mat_add_256(const float *X, int ldx, const float *Y, int ldy, float *Z, int ldz) {
    for (int i = 0; i < 256; ++i) {
        const float *x = X + (size_t)i * ldx, *y = Y + (size_t)i * ldy;
        float *z = Z + (size_t)i * ldz;
        for (int j = 0; j < 256; j += 16) {
            _mm256_storeu_ps(z + j,     _mm256_add_ps(_mm256_loadu_ps(x + j),     _mm256_loadu_ps(y + j)));
            _mm256_storeu_ps(z + j + 8, _mm256_add_ps(_mm256_loadu_ps(x + j + 8), _mm256_loadu_ps(y + j + 8)));
        }
    }
}

static __attribute__((noinline)) void mat_sub_256(const float *X, int ldx, const float *Y, int ldy, float *Z, int ldz) {
    for (int i = 0; i < 256; ++i) {
        const float *x = X + (size_t)i * ldx, *y = Y + (size_t)i * ldy;
        float *z = Z + (size_t)i * ldz;
        for (int j = 0; j < 256; j += 16) {
            _mm256_storeu_ps(z + j,     _mm256_sub_ps(_mm256_loadu_ps(x + j),     _mm256_loadu_ps(y + j)));
            _mm256_storeu_ps(z + j + 8, _mm256_sub_ps(_mm256_loadu_ps(x + j + 8), _mm256_loadu_ps(y + j + 8)));
        }
    }
}

static __attribute__((noinline)) void strassen_256(
    const float * restrict A, int lda, const float * restrict B, int ldb, float * restrict C, int ldc)
{
    const float *A11 = A, *A12 = A + 128, *A21 = A + (size_t)128 * lda, *A22 = A21 + 128;
    const float *B11 = B, *B12 = B + 128, *B21 = B + (size_t)128 * ldb, *B22 = B21 + 128;
    float *C11 = C, *C12 = C + 128, *C21 = C + (size_t)128 * ldc, *C22 = C21 + 128;

    mat_sub_128_xi(A11, lda, A21, lda, ws.Xb1, ws.xi);
    sub_packB_128_eta(B22, ldb, B12, ldb, ws.Yb1, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Yb1, C21, ldc, ws.xi, ws.neg_eta);

    mat_add_128_xi(A21, lda, A22, lda, ws.Xb1, ws.xi);
    sub_packB_128_eta(B12, ldb, B11, ldb, ws.Yb1, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Yb1, C22, ldc, ws.xi, ws.neg_eta);

    mat_sub_128_xi(ws.Xb1, 128, A11, lda, ws.Xb1, ws.xi);
    sub_row_minus_packed_128_eta(B22, ldb, ws.Yb1, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Yb1, C12, ldc, ws.xi, ws.neg_eta);

    mat_sub_128_xi(A12, lda, ws.Xb1, 128, ws.Xb1, ws.xi);
    pack_B_128_eta(B22, ldb, ws.Bp128, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Bp128, C11, ldc, ws.xi, ws.neg_eta);

    copy_A_128_xi(A11, lda, ws.Acopy, ws.xi);
    pack_B_128_eta(B11, ldb, ws.Bp128, ws.neg_eta);
    recover_tiles_128(ws.Acopy, ws.Bp128, C,ldc,ws.Xb1,ws.xi,ws.neg_eta);

    copy_A_128_xi(A22, lda, ws.Acopy, ws.xi);
    sub_packed_minus_row_128_eta(ws.Yb1, B21, ldb, ws.neg_eta);
    run_bp_128_sub(ws.Acopy, ws.Yb1, C21, ldc, ws.xi, ws.neg_eta);

    copy_A_128_xi(A12, lda, ws.Acopy, ws.xi);
    pack_B_128_eta(B21, ldb, ws.Bp128, ws.neg_eta);
    run_bp_128_addx(ws.Acopy, ws.Bp128, C11, ldc, ws.xi, ws.neg_eta, ws.Xb1);
}

static void strassen_512(const float * restrict A, const float * restrict B, float * restrict C) {
    const int lda = 512, ldb = 512, ldc = 512;
    const float *A11 = A, *A12 = A + 256, *A21 = A + 256 * 512, *A22 = A21 + 256;
    const float *B11 = B, *B12 = B + 256, *B21 = B + 256 * 512, *B22 = B21 + 256;
    float *C11 = C, *C12 = C + 256, *C21 = C + 256 * 512, *C22 = C21 + 256;


    for(int i=0;i<256;++i) for(int j=0;j<256;++j){
        int q=i*512+j,out=i*256+j;
        float a11=A11[q],a21=A21[q],a22=A22[q];
        float b11=B11[q],b12=B12[q],b22=B22[q];
        float s1=a21+a22,t1=b12-b11;
        ws.StageA[0][out]=s1;ws.StageB[0][out]=t1;
        ws.Xb0[out]=s1-a11;ws.Yb0[out]=b22-t1;
        ws.StageA[1][out]=a11-a21; ws.StageB[1][out]=b22-b12;
    }
    strassen_256(ws.StageA[1],256,ws.StageB[1],256,C21,ldc);
    strassen_256(ws.StageA[0],256,ws.StageB[0],256,C22,ldc);
    strassen_256(ws.Xb0,256,ws.Yb0,256,C12,ldc);

    mat_sub_256(A12, lda, ws.Xb0, 256, ws.Xb0, 256);
    strassen_256(ws.Xb0, 256, B22, ldb, C11, ldc);

    strassen_256(A11, lda, B11, ldb, ws.Xb0, 256);

    for (int i = 0; i < 256; ++i) {
        const float *x = ws.Xb0 + (size_t)i * 256;
        float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
        float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
        for (int j = 0; j < 256; j += 16) {
            __m256 u2a = _mm256_add_ps(_mm256_load_ps(x + j),     _mm256_loadu_ps(c12 + j));
            __m256 u2b = _mm256_add_ps(_mm256_load_ps(x + j + 8), _mm256_loadu_ps(c12 + j + 8));
            __m256 u3a = _mm256_add_ps(u2a, _mm256_loadu_ps(c21 + j));
            __m256 u3b = _mm256_add_ps(u2b, _mm256_loadu_ps(c21 + j + 8));
            __m256 p5a = _mm256_loadu_ps(c22 + j);
            __m256 p5b = _mm256_loadu_ps(c22 + j + 8);
            _mm256_storeu_ps(c21 + j,     u3a);
            _mm256_storeu_ps(c21 + j + 8, u3b);
            _mm256_storeu_ps(c22 + j,     _mm256_add_ps(u3a, p5a));
            _mm256_storeu_ps(c22 + j + 8, _mm256_add_ps(u3b, p5b));
            _mm256_storeu_ps(c12 + j,     _mm256_add_ps(_mm256_add_ps(u2a, p5a), _mm256_loadu_ps(c11 + j)));
            _mm256_storeu_ps(c12 + j + 8, _mm256_add_ps(_mm256_add_ps(u2b, p5b), _mm256_loadu_ps(c11 + j + 8)));
        }
    }

    mat_sub_256(ws.Yb0, 256, B21, ldb, ws.Yb0, 256);
    strassen_256(A22, lda, ws.Yb0, 256, C11, ldc);
    strassen_256(A12, lda, B21, ldb, ws.Yb0, 256);

    for (int i = 0; i < 256; ++i) {
        const float *x = ws.Xb0 + (size_t)i * 256, *y = ws.Yb0 + (size_t)i * 256;
        float *c11 = C11 + (size_t)i * ldc, *c21 = C21 + (size_t)i * ldc;
        for (int j = 0; j < 256; j += 16) {
            __m256 p4a = _mm256_loadu_ps(c11 + j);
            __m256 p4b = _mm256_loadu_ps(c11 + j + 8);
            _mm256_storeu_ps(c21 + j,     _mm256_sub_ps(_mm256_loadu_ps(c21 + j),     p4a));
            _mm256_storeu_ps(c21 + j + 8, _mm256_sub_ps(_mm256_loadu_ps(c21 + j + 8), p4b));
            _mm256_storeu_ps(c11 + j,     _mm256_add_ps(_mm256_load_ps(x + j),     _mm256_load_ps(y + j)));
            _mm256_storeu_ps(c11 + j + 8, _mm256_add_ps(_mm256_load_ps(x + j + 8), _mm256_load_ps(y + j + 8)));
        }
    }
}

#endif

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 512) | (N ^ 512) | (K ^ 512)) == 0, 1)) {
        strassen_512(A, B, C);
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
