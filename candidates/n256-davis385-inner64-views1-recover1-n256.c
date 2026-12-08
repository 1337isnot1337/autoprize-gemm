/* Applies the balanced 64x64 leaf to seven-subproduct Winograd recursions, with a 28-scalar paired prefix per input row. */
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

#define BP_STRIDE (64 * 16 + 16)

static struct {
    float Xb0[128 * 128];       float p00[16];
    float Yb0[128 * 128];       float p01[16];
    float Xb1[64 * 64];       float p0[16];
    float Yb1[4 * BP_STRIDE];   float p1[16];
    float Bp128[4 * BP_STRIDE]; float p2[16];
    float Acopy[64 * 64];     float p3[16];
    float xi[64];              float p4[16];
    float neg_eta[64];
} ws __attribute__((aligned(64)));

#define STD128_K(oa, ob) \
            "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
            "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
            "vbroadcastss " #oa "(%[as]),      %%ymm12\n\t" \
            "vbroadcastss " #oa "+256(%[as]),  %%ymm13\n\t" \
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
            TRK128_ROW( 256, oa, "ymm2", "ymm3") \
            TRK128_ROW(512, oa, "ymm4", "ymm5") \
            TRK128_ROW(768, oa, "ymm6", "ymm7")

#define BOTH_128(sa,so,pa,po) \
            "vmovaps " #so "(%[bp]),    %%ymm8\n\t" \
            "vmovaps " #so "+32(%[bp]), %%ymm9\n\t" \
            "vbroadcastss " #sa "(%[as]),      %%ymm12\n\t" \
            "vbroadcastss " #sa "+256(%[as]),  %%ymm13\n\t" \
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
            TRK128_ROW(   0, pa, "ymm0", "ymm1") \
            TRK128_ROW( 256, pa, "ymm2", "ymm3") \
            TRK128_ROW(512, pa, "ymm4", "ymm5") \
            TRK128_ROW(768, pa, "ymm6", "ymm7")


#define MIX128_CORE \
"movq $7, %[gcnt]\n\t" \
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
STD128_K(0,0)

static __attribute__((noinline)) void run_bp_128_store(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 4; ++jb) {
        const float *at = A128, *as = A128 + 28;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 16, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $912, %[at]\n\t" "addq $884, %[as]\n\t" "subq $4032, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}

static __attribute__((noinline)) void recover_tiles(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,float * restrict save,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 4; ++jb) {
        const float *at = A128, *as = A128 + 28;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        float *dp=cp+64*ldc,*sp=save+jb*16;
        ptrdiff_t icnt = 16, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE
            "vmovups %%ymm0, 0(%[sp])\n\t"
            "vaddps 256(%[cp]), %%ymm0, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 256(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[cp])\n\t"
            "vmovups %%ymm1, 32(%[sp])\n\t"
            "vaddps 288(%[cp]), %%ymm1, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 288(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "vmovups %%ymm2, 256(%[sp])\n\t"
            "vaddps 256(%[cp]), %%ymm2, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 256(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[cp])\n\t"
            "vmovups %%ymm3, 288(%[sp])\n\t"
            "vaddps 288(%[cp]), %%ymm3, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 288(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "vmovups %%ymm4, 512(%[sp])\n\t"
            "vaddps 256(%[cp]), %%ymm4, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 256(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[cp])\n\t"
            "vmovups %%ymm5, 544(%[sp])\n\t"
            "vaddps 288(%[cp]), %%ymm5, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 288(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "vmovups %%ymm6, 768(%[sp])\n\t"
            "vaddps 256(%[cp]), %%ymm6, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 256(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[cp])\n\t"
            "vmovups %%ymm7, 800(%[sp])\n\t"
            "vaddps 288(%[cp]), %%ymm7, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 288(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "addq $1024, %[sp]\n\t"
            "addq $912, %[at]\n\t" "addq $884, %[as]\n\t" "subq $4032, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [dp] "+&r"(dp),[sp] "+&r"(sp), [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}

static __attribute__((noinline)) void run_bp_128_sub(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 4; ++jb) {
        const float *at = A128, *as = A128 + 28;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 16, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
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
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $912, %[at]\n\t" "addq $884, %[as]\n\t" "subq $4032, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}

static __attribute__((noinline)) void run_bp_128_addx(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta, const float * restrict X128)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 4; ++jb) {
        const float *at = A128, *as = A128 + 28;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        const float *xsrc = X128 + jb * 16;
        ptrdiff_t icnt = 16, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE
            "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps  256(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  288(%[x]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 512(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 544(%[x]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 768(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 800(%[x]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $1024, %[x]\n\t"
            "addq $912, %[at]\n\t" "addq $884, %[as]\n\t" "subq $4032, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [x] "+&r"(xsrc), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}

#undef STD128_K
#undef TRK128_ROW
#undef TRK128_PAIR
#undef MIX128_CORE

static __attribute__((noinline)) void copy_A_128_xi(const float *x,int ldx,float *dst,float *xi){
    for(int i=0;i<64;i+=4) {
        __m256 p01=_mm256_setzero_ps(), p23=p01;
        for(int k=0;k<24;k+=8) {
            __m256 v0=_mm256_loadu_ps(x+(i+0)*ldx+k); _mm256_store_ps(dst+(i+0)*64+k,v0);
            __m256 v1=_mm256_loadu_ps(x+(i+1)*ldx+k); _mm256_store_ps(dst+(i+1)*64+k,v1);
            __m256 v2=_mm256_loadu_ps(x+(i+2)*ldx+k); _mm256_store_ps(dst+(i+2)*64+k,v2);
            __m256 v3=_mm256_loadu_ps(x+(i+3)*ldx+k); _mm256_store_ps(dst+(i+3)*64+k,v3);
            p01=_mm256_fmadd_ps(_mm256_shuffle_ps(v0,v1,0x88),_mm256_shuffle_ps(v0,v1,0xDD),p01);
            p23=_mm256_fmadd_ps(_mm256_shuffle_ps(v2,v3,0x88),_mm256_shuffle_ps(v2,v3,0xDD),p23);
        }
        for(int r=0;r<4;++r) for(int k=24;k<64;k+=8) {
            _mm256_store_ps(dst+(i+r)*64+k,_mm256_loadu_ps(x+(i+r)*ldx+k));
        }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
    __m128 l0=_mm_load_ps(dst+i*64+24),l1=_mm_load_ps(dst+(i+1)*64+24);
    __m128 l2=_mm_load_ps(dst+(i+2)*64+24),l3=_mm_load_ps(dst+(i+3)*64+24);
    s01=_mm_fmadd_ps(_mm_shuffle_ps(l0,l1,0x88),_mm_shuffle_ps(l0,l1,0xdd),s01);
    s23=_mm_fmadd_ps(_mm_shuffle_ps(l2,l3,0x88),_mm_shuffle_ps(l2,l3,0xdd),s23);
    _mm_store_ps(xi+i, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
    }
}
static __attribute__((noinline)) void mat_add_128_xi(const float *x,int ldx,const float *y,int ldy,float *dst,float *xi){
    for(int i=0;i<64;i+=4) {
        __m256 p01=_mm256_setzero_ps(), p23=p01;
        for(int k=0;k<24;k+=8) {
            __m256 v0=_mm256_add_ps(_mm256_loadu_ps(x+(i+0)*ldx+k),_mm256_loadu_ps(y+(i+0)*ldy+k)); _mm256_store_ps(dst+(i+0)*64+k,v0);
            __m256 v1=_mm256_add_ps(_mm256_loadu_ps(x+(i+1)*ldx+k),_mm256_loadu_ps(y+(i+1)*ldy+k)); _mm256_store_ps(dst+(i+1)*64+k,v1);
            __m256 v2=_mm256_add_ps(_mm256_loadu_ps(x+(i+2)*ldx+k),_mm256_loadu_ps(y+(i+2)*ldy+k)); _mm256_store_ps(dst+(i+2)*64+k,v2);
            __m256 v3=_mm256_add_ps(_mm256_loadu_ps(x+(i+3)*ldx+k),_mm256_loadu_ps(y+(i+3)*ldy+k)); _mm256_store_ps(dst+(i+3)*64+k,v3);
            p01=_mm256_fmadd_ps(_mm256_shuffle_ps(v0,v1,0x88),_mm256_shuffle_ps(v0,v1,0xDD),p01);
            p23=_mm256_fmadd_ps(_mm256_shuffle_ps(v2,v3,0x88),_mm256_shuffle_ps(v2,v3,0xDD),p23);
        }
        for(int r=0;r<4;++r) for(int k=24;k<64;k+=8) {
            _mm256_store_ps(dst+(i+r)*64+k,_mm256_add_ps(_mm256_loadu_ps(x+(i+r)*ldx+k),_mm256_loadu_ps(y+(i+r)*ldy+k)));
        }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
    __m128 l0=_mm_load_ps(dst+i*64+24),l1=_mm_load_ps(dst+(i+1)*64+24);
    __m128 l2=_mm_load_ps(dst+(i+2)*64+24),l3=_mm_load_ps(dst+(i+3)*64+24);
    s01=_mm_fmadd_ps(_mm_shuffle_ps(l0,l1,0x88),_mm_shuffle_ps(l0,l1,0xdd),s01);
    s23=_mm_fmadd_ps(_mm_shuffle_ps(l2,l3,0x88),_mm_shuffle_ps(l2,l3,0xdd),s23);
    _mm_store_ps(xi+i, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
    }
}
static __attribute__((noinline)) void mat_sub_128_xi(const float *x,int ldx,const float *y,int ldy,float *dst,float *xi){
    for(int i=0;i<64;i+=4) {
        __m256 p01=_mm256_setzero_ps(), p23=p01;
        for(int k=0;k<24;k+=8) {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(x+(i+0)*ldx+k),_mm256_loadu_ps(y+(i+0)*ldy+k)); _mm256_store_ps(dst+(i+0)*64+k,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(x+(i+1)*ldx+k),_mm256_loadu_ps(y+(i+1)*ldy+k)); _mm256_store_ps(dst+(i+1)*64+k,v1);
            __m256 v2=_mm256_sub_ps(_mm256_loadu_ps(x+(i+2)*ldx+k),_mm256_loadu_ps(y+(i+2)*ldy+k)); _mm256_store_ps(dst+(i+2)*64+k,v2);
            __m256 v3=_mm256_sub_ps(_mm256_loadu_ps(x+(i+3)*ldx+k),_mm256_loadu_ps(y+(i+3)*ldy+k)); _mm256_store_ps(dst+(i+3)*64+k,v3);
            p01=_mm256_fmadd_ps(_mm256_shuffle_ps(v0,v1,0x88),_mm256_shuffle_ps(v0,v1,0xDD),p01);
            p23=_mm256_fmadd_ps(_mm256_shuffle_ps(v2,v3,0x88),_mm256_shuffle_ps(v2,v3,0xDD),p23);
        }
        for(int r=0;r<4;++r) for(int k=24;k<64;k+=8) {
            _mm256_store_ps(dst+(i+r)*64+k,_mm256_sub_ps(_mm256_loadu_ps(x+(i+r)*ldx+k),_mm256_loadu_ps(y+(i+r)*ldy+k)));
        }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
    __m128 l0=_mm_load_ps(dst+i*64+24),l1=_mm_load_ps(dst+(i+1)*64+24);
    __m128 l2=_mm_load_ps(dst+(i+2)*64+24),l3=_mm_load_ps(dst+(i+3)*64+24);
    s01=_mm_fmadd_ps(_mm_shuffle_ps(l0,l1,0x88),_mm_shuffle_ps(l0,l1,0xdd),s01);
    s23=_mm_fmadd_ps(_mm_shuffle_ps(l2,l3,0x88),_mm_shuffle_ps(l2,l3,0xdd),s23);
    _mm_store_ps(xi+i, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
    }
}
static __attribute__((noinline)) void pack_B_128_eta(const float *X,int ldx,float *Bp,float *neg_eta) {
 for(int j=0;j<64;j+=16) {
    float *dst=Bp+j/16*BP_STRIDE;
    __m256 e00=_mm256_setzero_ps(),e01=e00;
    for(int g=0;g<7;++g,dst+=144) {
        {
            __m256 v0=_mm256_loadu_ps(X+(28+5*g)*ldx+j+0); _mm256_store_ps(dst+0,v0);
            __m256 v1=_mm256_loadu_ps(X+(28+5*g)*ldx+j+8); _mm256_store_ps(dst+8,v1);
        }
        {
            __m256 v0=_mm256_loadu_ps(X+(29+5*g)*ldx+j+0); _mm256_store_ps(dst+16,v0);
            __m256 v1=_mm256_loadu_ps(X+(29+5*g)*ldx+j+8); _mm256_store_ps(dst+24,v1);
        }
        {
            __m256 v0=_mm256_loadu_ps(X+(4*g)*ldx+j+0); _mm256_store_ps(dst+32,v0);
            __m256 v1=_mm256_loadu_ps(X+(4*g)*ldx+j+8); _mm256_store_ps(dst+40,v1);
        }
        {
            __m256 v0=_mm256_loadu_ps(X+(4*g+1)*ldx+j+0); _mm256_store_ps(dst+48,v0);
            e00=_mm256_fnmadd_ps(_mm256_load_ps(dst+32),v0,e00);
            __m256 v1=_mm256_loadu_ps(X+(4*g+1)*ldx+j+8); _mm256_store_ps(dst+56,v1);
            e01=_mm256_fnmadd_ps(_mm256_load_ps(dst+40),v1,e01);
        }
        {
            __m256 v0=_mm256_loadu_ps(X+(30+5*g)*ldx+j+0); _mm256_store_ps(dst+64,v0);
            __m256 v1=_mm256_loadu_ps(X+(30+5*g)*ldx+j+8); _mm256_store_ps(dst+72,v1);
        }
        {
            __m256 v0=_mm256_loadu_ps(X+(31+5*g)*ldx+j+0); _mm256_store_ps(dst+80,v0);
            __m256 v1=_mm256_loadu_ps(X+(31+5*g)*ldx+j+8); _mm256_store_ps(dst+88,v1);
        }
        {
            __m256 v0=_mm256_loadu_ps(X+(4*g+2)*ldx+j+0); _mm256_store_ps(dst+96,v0);
            __m256 v1=_mm256_loadu_ps(X+(4*g+2)*ldx+j+8); _mm256_store_ps(dst+104,v1);
        }
        {
            __m256 v0=_mm256_loadu_ps(X+(4*g+3)*ldx+j+0); _mm256_store_ps(dst+112,v0);
            e00=_mm256_fnmadd_ps(_mm256_load_ps(dst+96),v0,e00);
            __m256 v1=_mm256_loadu_ps(X+(4*g+3)*ldx+j+8); _mm256_store_ps(dst+120,v1);
            e01=_mm256_fnmadd_ps(_mm256_load_ps(dst+104),v1,e01);
        }
        {
            __m256 v0=_mm256_loadu_ps(X+(32+5*g)*ldx+j+0); _mm256_store_ps(dst+128,v0);
            __m256 v1=_mm256_loadu_ps(X+(32+5*g)*ldx+j+8); _mm256_store_ps(dst+136,v1);
        }
    }
    {
        __m256 v0=_mm256_loadu_ps(X+(63)*ldx+j+0); _mm256_store_ps(dst+0,v0);
        __m256 v1=_mm256_loadu_ps(X+(63)*ldx+j+8); _mm256_store_ps(dst+8,v1);
    }
    _mm256_store_ps(neg_eta+j+0,e00);
    _mm256_store_ps(neg_eta+j+8,e01);
 }
}
static __attribute__((noinline)) void sub_packB_128_eta(const float *X,int ldx,const float *Y,int ldy,float *Bp,float *neg_eta) {
 for(int j=0;j<64;j+=16) {
    float *dst=Bp+j/16*BP_STRIDE;
    __m256 e00=_mm256_setzero_ps(),e01=e00;
    for(int g=0;g<7;++g,dst+=144) {
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(28+5*g)*ldx+j+0),_mm256_loadu_ps(Y+(28+5*g)*ldy+j+0)); _mm256_store_ps(dst+0,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(28+5*g)*ldx+j+8),_mm256_loadu_ps(Y+(28+5*g)*ldy+j+8)); _mm256_store_ps(dst+8,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(29+5*g)*ldx+j+0),_mm256_loadu_ps(Y+(29+5*g)*ldy+j+0)); _mm256_store_ps(dst+16,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(29+5*g)*ldx+j+8),_mm256_loadu_ps(Y+(29+5*g)*ldy+j+8)); _mm256_store_ps(dst+24,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g)*ldx+j+0),_mm256_loadu_ps(Y+(4*g)*ldy+j+0)); _mm256_store_ps(dst+32,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g)*ldx+j+8),_mm256_loadu_ps(Y+(4*g)*ldy+j+8)); _mm256_store_ps(dst+40,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g+1)*ldx+j+0),_mm256_loadu_ps(Y+(4*g+1)*ldy+j+0)); _mm256_store_ps(dst+48,v0);
            e00=_mm256_fnmadd_ps(_mm256_load_ps(dst+32),v0,e00);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g+1)*ldx+j+8),_mm256_loadu_ps(Y+(4*g+1)*ldy+j+8)); _mm256_store_ps(dst+56,v1);
            e01=_mm256_fnmadd_ps(_mm256_load_ps(dst+40),v1,e01);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(30+5*g)*ldx+j+0),_mm256_loadu_ps(Y+(30+5*g)*ldy+j+0)); _mm256_store_ps(dst+64,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(30+5*g)*ldx+j+8),_mm256_loadu_ps(Y+(30+5*g)*ldy+j+8)); _mm256_store_ps(dst+72,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(31+5*g)*ldx+j+0),_mm256_loadu_ps(Y+(31+5*g)*ldy+j+0)); _mm256_store_ps(dst+80,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(31+5*g)*ldx+j+8),_mm256_loadu_ps(Y+(31+5*g)*ldy+j+8)); _mm256_store_ps(dst+88,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g+2)*ldx+j+0),_mm256_loadu_ps(Y+(4*g+2)*ldy+j+0)); _mm256_store_ps(dst+96,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g+2)*ldx+j+8),_mm256_loadu_ps(Y+(4*g+2)*ldy+j+8)); _mm256_store_ps(dst+104,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g+3)*ldx+j+0),_mm256_loadu_ps(Y+(4*g+3)*ldy+j+0)); _mm256_store_ps(dst+112,v0);
            e00=_mm256_fnmadd_ps(_mm256_load_ps(dst+96),v0,e00);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g+3)*ldx+j+8),_mm256_loadu_ps(Y+(4*g+3)*ldy+j+8)); _mm256_store_ps(dst+120,v1);
            e01=_mm256_fnmadd_ps(_mm256_load_ps(dst+104),v1,e01);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(32+5*g)*ldx+j+0),_mm256_loadu_ps(Y+(32+5*g)*ldy+j+0)); _mm256_store_ps(dst+128,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(32+5*g)*ldx+j+8),_mm256_loadu_ps(Y+(32+5*g)*ldy+j+8)); _mm256_store_ps(dst+136,v1);
        }
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(63)*ldx+j+0),_mm256_loadu_ps(Y+(63)*ldy+j+0)); _mm256_store_ps(dst+0,v0);
        __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(63)*ldx+j+8),_mm256_loadu_ps(Y+(63)*ldy+j+8)); _mm256_store_ps(dst+8,v1);
    }
    _mm256_store_ps(neg_eta+j+0,e00);
    _mm256_store_ps(neg_eta+j+8,e01);
 }
}
static __attribute__((noinline)) void sub_row_minus_packed_128_eta(const float *X,int ldx,float *Bp,float *neg_eta) {
 for(int j=0;j<64;j+=16) {
    float *dst=Bp+j/16*BP_STRIDE;
    __m256 e00=_mm256_setzero_ps(),e01=e00;
    for(int g=0;g<7;++g,dst+=144) {
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(28+5*g)*ldx+j+0),_mm256_load_ps(dst+0)); _mm256_store_ps(dst+0,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(28+5*g)*ldx+j+8),_mm256_load_ps(dst+8)); _mm256_store_ps(dst+8,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(29+5*g)*ldx+j+0),_mm256_load_ps(dst+16)); _mm256_store_ps(dst+16,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(29+5*g)*ldx+j+8),_mm256_load_ps(dst+24)); _mm256_store_ps(dst+24,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g)*ldx+j+0),_mm256_load_ps(dst+32)); _mm256_store_ps(dst+32,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g)*ldx+j+8),_mm256_load_ps(dst+40)); _mm256_store_ps(dst+40,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g+1)*ldx+j+0),_mm256_load_ps(dst+48)); _mm256_store_ps(dst+48,v0);
            e00=_mm256_fnmadd_ps(_mm256_load_ps(dst+32),v0,e00);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g+1)*ldx+j+8),_mm256_load_ps(dst+56)); _mm256_store_ps(dst+56,v1);
            e01=_mm256_fnmadd_ps(_mm256_load_ps(dst+40),v1,e01);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(30+5*g)*ldx+j+0),_mm256_load_ps(dst+64)); _mm256_store_ps(dst+64,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(30+5*g)*ldx+j+8),_mm256_load_ps(dst+72)); _mm256_store_ps(dst+72,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(31+5*g)*ldx+j+0),_mm256_load_ps(dst+80)); _mm256_store_ps(dst+80,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(31+5*g)*ldx+j+8),_mm256_load_ps(dst+88)); _mm256_store_ps(dst+88,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g+2)*ldx+j+0),_mm256_load_ps(dst+96)); _mm256_store_ps(dst+96,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g+2)*ldx+j+8),_mm256_load_ps(dst+104)); _mm256_store_ps(dst+104,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g+3)*ldx+j+0),_mm256_load_ps(dst+112)); _mm256_store_ps(dst+112,v0);
            e00=_mm256_fnmadd_ps(_mm256_load_ps(dst+96),v0,e00);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(4*g+3)*ldx+j+8),_mm256_load_ps(dst+120)); _mm256_store_ps(dst+120,v1);
            e01=_mm256_fnmadd_ps(_mm256_load_ps(dst+104),v1,e01);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(32+5*g)*ldx+j+0),_mm256_load_ps(dst+128)); _mm256_store_ps(dst+128,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(32+5*g)*ldx+j+8),_mm256_load_ps(dst+136)); _mm256_store_ps(dst+136,v1);
        }
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(63)*ldx+j+0),_mm256_load_ps(dst+0)); _mm256_store_ps(dst+0,v0);
        __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(63)*ldx+j+8),_mm256_load_ps(dst+8)); _mm256_store_ps(dst+8,v1);
    }
    _mm256_store_ps(neg_eta+j+0,e00);
    _mm256_store_ps(neg_eta+j+8,e01);
 }
}
static __attribute__((noinline)) void sub_packed_minus_row_128_eta(float *Bp,const float *Y,int ldy,float *neg_eta) {
 for(int j=0;j<64;j+=16) {
    float *dst=Bp+j/16*BP_STRIDE;
    __m256 e00=_mm256_setzero_ps(),e01=e00;
    for(int g=0;g<7;++g,dst+=144) {
        {
            __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+0),_mm256_loadu_ps(Y+(28+5*g)*ldy+j+0)); _mm256_store_ps(dst+0,v0);
            __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+8),_mm256_loadu_ps(Y+(28+5*g)*ldy+j+8)); _mm256_store_ps(dst+8,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+16),_mm256_loadu_ps(Y+(29+5*g)*ldy+j+0)); _mm256_store_ps(dst+16,v0);
            __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+24),_mm256_loadu_ps(Y+(29+5*g)*ldy+j+8)); _mm256_store_ps(dst+24,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+32),_mm256_loadu_ps(Y+(4*g)*ldy+j+0)); _mm256_store_ps(dst+32,v0);
            __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+40),_mm256_loadu_ps(Y+(4*g)*ldy+j+8)); _mm256_store_ps(dst+40,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+48),_mm256_loadu_ps(Y+(4*g+1)*ldy+j+0)); _mm256_store_ps(dst+48,v0);
            e00=_mm256_fnmadd_ps(_mm256_load_ps(dst+32),v0,e00);
            __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+56),_mm256_loadu_ps(Y+(4*g+1)*ldy+j+8)); _mm256_store_ps(dst+56,v1);
            e01=_mm256_fnmadd_ps(_mm256_load_ps(dst+40),v1,e01);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+64),_mm256_loadu_ps(Y+(30+5*g)*ldy+j+0)); _mm256_store_ps(dst+64,v0);
            __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+72),_mm256_loadu_ps(Y+(30+5*g)*ldy+j+8)); _mm256_store_ps(dst+72,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+80),_mm256_loadu_ps(Y+(31+5*g)*ldy+j+0)); _mm256_store_ps(dst+80,v0);
            __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+88),_mm256_loadu_ps(Y+(31+5*g)*ldy+j+8)); _mm256_store_ps(dst+88,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+96),_mm256_loadu_ps(Y+(4*g+2)*ldy+j+0)); _mm256_store_ps(dst+96,v0);
            __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+104),_mm256_loadu_ps(Y+(4*g+2)*ldy+j+8)); _mm256_store_ps(dst+104,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+112),_mm256_loadu_ps(Y+(4*g+3)*ldy+j+0)); _mm256_store_ps(dst+112,v0);
            e00=_mm256_fnmadd_ps(_mm256_load_ps(dst+96),v0,e00);
            __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+120),_mm256_loadu_ps(Y+(4*g+3)*ldy+j+8)); _mm256_store_ps(dst+120,v1);
            e01=_mm256_fnmadd_ps(_mm256_load_ps(dst+104),v1,e01);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+128),_mm256_loadu_ps(Y+(32+5*g)*ldy+j+0)); _mm256_store_ps(dst+128,v0);
            __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+136),_mm256_loadu_ps(Y+(32+5*g)*ldy+j+8)); _mm256_store_ps(dst+136,v1);
        }
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+0),_mm256_loadu_ps(Y+(63)*ldy+j+0)); _mm256_store_ps(dst+0,v0);
        __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+8),_mm256_loadu_ps(Y+(63)*ldy+j+8)); _mm256_store_ps(dst+8,v1);
    }
    _mm256_store_ps(neg_eta+j+0,e00);
    _mm256_store_ps(neg_eta+j+8,e01);
 }
}
static inline void mat_add_256(const float * restrict X, int ldx, const float * restrict Y, int ldy, float * restrict Z, int ldz) {
    for (int i = 0; i < 128; ++i) {
        const float *x = X + (size_t)i * ldx, *y = Y + (size_t)i * ldy;
        float *z = Z + (size_t)i * ldz;
        for (int j = 0; j < 128; j += 16) {
            _mm256_storeu_ps(z + j,     _mm256_add_ps(_mm256_loadu_ps(x + j),     _mm256_loadu_ps(y + j)));
            _mm256_storeu_ps(z + j + 8, _mm256_add_ps(_mm256_loadu_ps(x + j + 8), _mm256_loadu_ps(y + j + 8)));
        }
    }
}

static inline void mat_sub_256(const float * restrict X, int ldx, const float * restrict Y, int ldy, float * restrict Z, int ldz) {
    for (int i = 0; i < 128; ++i) {
        const float *x = X + (size_t)i * ldx, *y = Y + (size_t)i * ldy;
        float *z = Z + (size_t)i * ldz;
        for (int j = 0; j < 128; j += 16) {
            _mm256_storeu_ps(z + j,     _mm256_sub_ps(_mm256_loadu_ps(x + j),     _mm256_loadu_ps(y + j)));
            _mm256_storeu_ps(z + j + 8, _mm256_sub_ps(_mm256_loadu_ps(x + j + 8), _mm256_loadu_ps(y + j + 8)));
        }
    }
}

#define STD128_K_v128(oa, ob) \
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

        #define TRK128_ROW_v128(ro, oa, c0, c1) \
            "vbroadcastss " #ro "+" #oa "(%[at]),   %%ymm12\n\t" \
            "vbroadcastss " #ro "+" #oa "+4(%[at]), %%ymm13\n\t" \
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
            "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
            "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
            "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
            "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

        #define TRK128_PAIR_v128(oa, ob) \
            "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
            "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
            "vmovaps " #ob "+64(%[bp]), %%ymm10\n\t" \
            "vmovaps " #ob "+96(%[bp]), %%ymm11\n\t" \
            TRK128_ROW_v128(   0, oa, "ymm0", "ymm1") \
            TRK128_ROW_v128( 512, oa, "ymm2", "ymm3") \
            TRK128_ROW_v128(1024, oa, "ymm4", "ymm5") \
            TRK128_ROW_v128(1536, oa, "ymm6", "ymm7")

#define BOTH_128_v128(sa,so,pa,po) \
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
            TRK128_ROW_v128(   0, pa, "ymm0", "ymm1") \
            TRK128_ROW_v128( 512, pa, "ymm2", "ymm3") \
            TRK128_ROW_v128(1024, pa, "ymm4", "ymm5") \
            TRK128_ROW_v128(1536, pa, "ymm6", "ymm7")


#define MIX128_CORE_v128 \
"movq $7, %[gcnt]\n\t" \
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
STD128_K_v128(0,0) \
BOTH_128_v128(4,64,0,128) \
STD128_K_v128(8,256) \
BOTH_128_v128(12,320,8,384) \
STD128_K_v128(16,512) \
"addq $16, %[at]\n\t" "addq $20, %[as]\n\t" "addq $576, %[bp]\n\t" \
"decq %[gcnt]\n\t" "jnz 1b\n\t" \
STD128_K_v128(0,0)

static __attribute__((noinline)) void recover_tiles_v128(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,float * restrict save,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 4; ++jb) {
        const float *at = A128, *as = A128 + 28;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        float *dp=cp+64*ldc,*sp=save+jb*16;
        ptrdiff_t icnt = 16, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v128
            "vmovups %%ymm0, 0(%[sp])\n\t"
            "vaddps 256(%[cp]), %%ymm0, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 256(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[cp])\n\t"
            "vmovups %%ymm1, 32(%[sp])\n\t"
            "vaddps 288(%[cp]), %%ymm1, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 288(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "vmovups %%ymm2, 256(%[sp])\n\t"
            "vaddps 256(%[cp]), %%ymm2, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 256(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[cp])\n\t"
            "vmovups %%ymm3, 288(%[sp])\n\t"
            "vaddps 288(%[cp]), %%ymm3, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 288(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "vmovups %%ymm4, 512(%[sp])\n\t"
            "vaddps 256(%[cp]), %%ymm4, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 256(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[cp])\n\t"
            "vmovups %%ymm5, 544(%[sp])\n\t"
            "vaddps 288(%[cp]), %%ymm5, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 288(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "vmovups %%ymm6, 768(%[sp])\n\t"
            "vaddps 256(%[cp]), %%ymm6, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 256(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[cp])\n\t"
            "vmovups %%ymm7, 800(%[sp])\n\t"
            "vaddps 288(%[cp]), %%ymm7, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 288(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "addq $1024, %[sp]\n\t"
            "addq $1936, %[at]\n\t" "addq $1908, %[as]\n\t" "subq $4032, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [dp] "+&r"(dp),[sp] "+&r"(sp), [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void run_bp_128_sub_v128(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 4; ++jb) {
        const float *at = A128, *as = A128 + 28;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 16, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v128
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
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $1936, %[at]\n\t" "addq $1908, %[as]\n\t" "subq $4032, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void run_bp_128_addx_v128(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta, const float * restrict X128)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 4; ++jb) {
        const float *at = A128, *as = A128 + 28;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        const float *xsrc = X128 + jb * 16;
        ptrdiff_t icnt = 16, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v128
            "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps  256(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  288(%[x]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 512(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 544(%[x]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 768(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 800(%[x]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $1024, %[x]\n\t"
            "addq $1936, %[at]\n\t" "addq $1908, %[as]\n\t" "subq $4032, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [x] "+&r"(xsrc), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
#define STD128_K_v256(oa, ob) \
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

        #define TRK128_ROW_v256(ro, oa, c0, c1) \
            "vbroadcastss " #ro "+" #oa "(%[at]),   %%ymm12\n\t" \
            "vbroadcastss " #ro "+" #oa "+4(%[at]), %%ymm13\n\t" \
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
            "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
            "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
            "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
            "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

        #define TRK128_PAIR_v256(oa, ob) \
            "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
            "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
            "vmovaps " #ob "+64(%[bp]), %%ymm10\n\t" \
            "vmovaps " #ob "+96(%[bp]), %%ymm11\n\t" \
            TRK128_ROW_v256(   0, oa, "ymm0", "ymm1") \
            TRK128_ROW_v256( 1024, oa, "ymm2", "ymm3") \
            TRK128_ROW_v256(2048, oa, "ymm4", "ymm5") \
            TRK128_ROW_v256(3072, oa, "ymm6", "ymm7")

#define BOTH_128_v256(sa,so,pa,po) \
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
            TRK128_ROW_v256(   0, pa, "ymm0", "ymm1") \
            TRK128_ROW_v256( 1024, pa, "ymm2", "ymm3") \
            TRK128_ROW_v256(2048, pa, "ymm4", "ymm5") \
            TRK128_ROW_v256(3072, pa, "ymm6", "ymm7")


#define MIX128_CORE_v256 \
"movq $7, %[gcnt]\n\t" \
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
STD128_K_v256(0,0) \
BOTH_128_v256(4,64,0,128) \
STD128_K_v256(8,256) \
BOTH_128_v256(12,320,8,384) \
STD128_K_v256(16,512) \
"addq $16, %[at]\n\t" "addq $20, %[as]\n\t" "addq $576, %[bp]\n\t" \
"decq %[gcnt]\n\t" "jnz 1b\n\t" \
STD128_K_v256(0,0)

static __attribute__((noinline)) void recover_tiles_v256(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,float * restrict save,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 4; ++jb) {
        const float *at = A128, *as = A128 + 28;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        float *dp=cp+64*ldc,*sp=save+jb*16;
        ptrdiff_t icnt = 16, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v256
            "vmovups %%ymm0, 0(%[sp])\n\t"
            "vaddps 256(%[cp]), %%ymm0, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 256(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[cp])\n\t"
            "vmovups %%ymm1, 32(%[sp])\n\t"
            "vaddps 288(%[cp]), %%ymm1, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 288(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "vmovups %%ymm2, 256(%[sp])\n\t"
            "vaddps 256(%[cp]), %%ymm2, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 256(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[cp])\n\t"
            "vmovups %%ymm3, 288(%[sp])\n\t"
            "vaddps 288(%[cp]), %%ymm3, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 288(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "vmovups %%ymm4, 512(%[sp])\n\t"
            "vaddps 256(%[cp]), %%ymm4, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 256(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[cp])\n\t"
            "vmovups %%ymm5, 544(%[sp])\n\t"
            "vaddps 288(%[cp]), %%ymm5, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 288(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "vmovups %%ymm6, 768(%[sp])\n\t"
            "vaddps 256(%[cp]), %%ymm6, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 256(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 256(%[cp])\n\t"
            "vmovups %%ymm7, 800(%[sp])\n\t"
            "vaddps 288(%[cp]), %%ymm7, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 288(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 288(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "addq $1024, %[sp]\n\t"
            "addq $3984, %[at]\n\t" "addq $3956, %[as]\n\t" "subq $4032, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [dp] "+&r"(dp),[sp] "+&r"(sp), [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void run_bp_128_sub_v256(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 4; ++jb) {
        const float *at = A128, *as = A128 + 28;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 16, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v256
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
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $3984, %[at]\n\t" "addq $3956, %[as]\n\t" "subq $4032, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void run_bp_128_addx_v256(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta, const float * restrict X128)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 4; ++jb) {
        const float *at = A128, *as = A128 + 28;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        const float *xsrc = X128 + jb * 16;
        ptrdiff_t icnt = 16, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v256
            "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps  256(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  288(%[x]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 512(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 544(%[x]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 768(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 800(%[x]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $1024, %[x]\n\t"
            "addq $3984, %[at]\n\t" "addq $3956, %[as]\n\t" "subq $4032, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [x] "+&r"(xsrc), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void view_sum(const float *a,int lda,float *xi) {
    for(int i=0;i<64;i+=4) {
        const float *b=a+i*lda; __m256 s01=_mm256_setzero_ps(),s23=s01;
        for(int k=0;k<24;k+=8) {
            __m256 a0=_mm256_loadu_ps(b+k),a1=_mm256_loadu_ps(b+lda+k),a2=_mm256_loadu_ps(b+2*lda+k),a3=_mm256_loadu_ps(b+3*lda+k);
            s01=_mm256_fmadd_ps(_mm256_shuffle_ps(a0,a1,0x88),_mm256_shuffle_ps(a0,a1,0xdd),s01);
            s23=_mm256_fmadd_ps(_mm256_shuffle_ps(a2,a3,0x88),_mm256_shuffle_ps(a2,a3,0xdd),s23);
        }
        __m128 a01=_mm_add_ps(_mm256_castps256_ps128(s01),_mm256_extractf128_ps(s01,1)),a23=_mm_add_ps(_mm256_castps256_ps128(s23),_mm256_extractf128_ps(s23,1));
        _mm_store_ps(xi+i,_mm_add_ps(_mm_shuffle_ps(a01,a23,0x88),_mm_shuffle_ps(a01,a23,0xdd)));
        for(int r=0;r<4;++r) for(int k=24;k<28;k+=2) xi[i+r]+=b[r*lda+k]*b[r*lda+k+1];
    }
}
static __attribute__((noinline)) void strassen_128(
    const float * restrict A, int lda, const float * restrict B, int ldb, float * restrict C, int ldc)
{
    const float *A11 = A, *A12 = A + 64, *A21 = A + (size_t)64 * lda, *A22 = A21 + 64;
    const float *B11 = B, *B12 = B + 64, *B21 = B + (size_t)64 * ldb, *B22 = B21 + 64;
    float *C11 = C, *C12 = C + 64, *C21 = C + (size_t)64 * ldc, *C22 = C21 + 64;

    mat_sub_128_xi(A11, lda, A21, lda, ws.Xb1, ws.xi);
    sub_packB_128_eta(B22, ldb, B12, ldb, ws.Yb1, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Yb1, C21, ldc, ws.xi, ws.neg_eta);

    mat_add_128_xi(A21, lda, A22, lda, ws.Xb1, ws.xi);
    sub_packB_128_eta(B12, ldb, B11, ldb, ws.Yb1, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Yb1, C22, ldc, ws.xi, ws.neg_eta);

    mat_sub_128_xi(ws.Xb1, 64, A11, lda, ws.Xb1, ws.xi);
    sub_row_minus_packed_128_eta(B22, ldb, ws.Yb1, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Yb1, C12, ldc, ws.xi, ws.neg_eta);

    mat_sub_128_xi(A12, lda, ws.Xb1, 64, ws.Xb1, ws.xi);
    pack_B_128_eta(B22, ldb, ws.Bp128, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Bp128, C11, ldc, ws.xi, ws.neg_eta);

    view_sum(A11,lda,ws.xi);
    pack_B_128_eta(B11, ldb, ws.Bp128, ws.neg_eta);
    if(lda==128) recover_tiles_v128(A11,ws.Bp128,C,ldc,ws.Xb1,ws.xi,ws.neg_eta); else recover_tiles_v256(A11,ws.Bp128,C,ldc,ws.Xb1,ws.xi,ws.neg_eta);
    view_sum(A22,lda,ws.xi);
    sub_packed_minus_row_128_eta(ws.Yb1, B21, ldb, ws.neg_eta);
    if(lda==128) run_bp_128_sub_v128(A22, ws.Yb1, C21, ldc, ws.xi, ws.neg_eta); else run_bp_128_sub_v256(A22, ws.Yb1, C21, ldc, ws.xi, ws.neg_eta);

    view_sum(A12,lda,ws.xi);
    pack_B_128_eta(B21, ldb, ws.Bp128, ws.neg_eta);
    if(lda==128) run_bp_128_addx_v128(A12, ws.Bp128, C11, ldc, ws.xi, ws.neg_eta, ws.Xb1); else run_bp_128_addx_v256(A12, ws.Bp128, C11, ldc, ws.xi, ws.neg_eta, ws.Xb1);
}

static void strassen_256(const float * restrict A, const float * restrict B, float * restrict C) {
    const int lda = 256, ldb = 256, ldc = 256;
    const float *A11 = A, *A12 = A + 128, *A21 = A + 128 * 256, *A22 = A21 + 128;
    const float *B11 = B, *B12 = B + 128, *B21 = B + 128 * 256, *B22 = B21 + 128;
    float *C11 = C, *C12 = C + 128, *C21 = C + 128 * 256, *C22 = C21 + 128;

    for(int i=0;i<128;++i) for(int j=0;j<128;++j){
        int q=i*256+j,t=i*128+j;
        ws.Xb0[t]=A11[q]-A21[q];ws.Yb0[t]=B22[q]-B12[q];
    }
    strassen_128(ws.Xb0, 128, ws.Yb0, 128, C21, ldc);

    for(int i=0;i<128;++i) for(int j=0;j<128;++j){
        int q=i*256+j,t=i*128+j;
        ws.Xb0[t]=A21[q]+A22[q];ws.Yb0[t]=B12[q]-B11[q];
    }
    strassen_128(ws.Xb0, 128, ws.Yb0, 128, C22, ldc);

    for(int i=0;i<128;++i) for(int j=0;j<128;++j){
        int q=i*256+j,t=i*128+j;
        ws.Xb0[t]=ws.Xb0[t]-A11[q];ws.Yb0[t]=B22[q]-ws.Yb0[t];
    }
    strassen_128(ws.Xb0, 128, ws.Yb0, 128, C12, ldc);

    for(int i=0;i<128;++i) for(int j=0;j<128;++j) ws.Xb0[i*128+j]=A12[i*256+j]-ws.Xb0[i*128+j];
    strassen_128(ws.Xb0, 128, B22, ldb, C11, ldc);

    strassen_128(A11, lda, B11, ldb, ws.Xb0, 128);

    for (int i = 0; i < 128; ++i) {
        const float *x = ws.Xb0 + (size_t)i * 128;
        float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
        float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
        for (int j = 0; j < 128; j += 16) {
            float *t4=ws.Yb0+i*128+j; const float *bs=B21+i*256+j;
            _mm256_store_ps(t4,_mm256_sub_ps(_mm256_load_ps(t4),_mm256_loadu_ps(bs)));
            _mm256_store_ps(t4+8,_mm256_sub_ps(_mm256_load_ps(t4+8),_mm256_loadu_ps(bs+8)));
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


    strassen_128(A22, lda, ws.Yb0, 128, C11, ldc);
    strassen_128(A12, lda, B21, ldb, ws.Yb0, 128);

    for (int i = 0; i < 128; ++i) {
        const float *x = ws.Xb0 + (size_t)i * 128, *y = ws.Yb0 + (size_t)i * 128;
        float *c11 = C11 + (size_t)i * ldc, *c21 = C21 + (size_t)i * ldc;
        for (int j = 0; j < 128; j += 16) {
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
    if (__builtin_expect(((M ^ 256) | (N ^ 256) | (K ^ 256)) == 0, 1)) {
        strassen_256(A, B, C);
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
