/* 64x64 seven-product recursion with a 32x32 mixed leaf; each 32-depth leaf has seven paired products and eighteen ordinary outer products. */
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

#define BP_STRIDE (32 * 16 + 16)

static struct {
    float Xb0[64 * 64];       float p00[16];
    float Yb0[64 * 64];       float p01[16];
    float Xb1[32 * 32];       float p0[16];
    float Yb1[2 * BP_STRIDE];   float p1[16];
    float Bp128[2 * BP_STRIDE]; float p2[16];
    float Acopy[32 * 32];     float p3[16];
    float xi[32];              float p4[16];
    float neg_eta[32];
} ws __attribute__((aligned(64)));

#define STD128_K(oa, ob) \
            "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
            "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
            "vbroadcastss " #oa "(%[as]),      %%ymm12\n\t" \
            "vbroadcastss " #oa "+128(%[as]),  %%ymm13\n\t" \
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
            "vbroadcastss " #oa "+256(%[as]), %%ymm14\n\t" \
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
            "vbroadcastss " #oa "+384(%[as]), %%ymm15\n\t" \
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
            TRK128_ROW( 128, oa, "ymm2", "ymm3") \
            TRK128_ROW(256, oa, "ymm4", "ymm5") \
            TRK128_ROW(384, oa, "ymm6", "ymm7")

#define BOTH_128(sa,so,pa,po) \
            "vmovaps " #so "(%[bp]),    %%ymm8\n\t" \
            "vmovaps " #so "+32(%[bp]), %%ymm9\n\t" \
            "vbroadcastss " #sa "(%[as]),      %%ymm12\n\t" \
            "vbroadcastss " #sa "+128(%[as]),  %%ymm13\n\t" \
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
            "vbroadcastss " #sa "+256(%[as]), %%ymm14\n\t" \
            "vmovaps " #po "+64(%[bp]), %%ymm10\n\t" \
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
            "vbroadcastss " #sa "+384(%[as]), %%ymm15\n\t" \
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
            TRK128_ROW( 128, pa, "ymm2", "ymm3") \
            TRK128_ROW(256, pa, "ymm4", "ymm5") \
            TRK128_ROW(384, pa, "ymm6", "ymm7")


#define MIX128_CORE \
"movq $3, %[gcnt]\n\t" \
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
STD128_K(0,0) \
BOTH_128(4,64,0,128) \
STD128_K(8,256) \
BOTH_128(12,320,8,384) \
STD128_K(16,512) \
STD128_K(20,576) \
BOTH_128(24,640,16,704) \
STD128_K(28,832) \
BOTH_128(32,896,24,960) \
STD128_K(36,1088) \
STD128_K(40,1152) \
BOTH_128(44,1216,32,1280) \
STD128_K(48,1408) \
BOTH_128(52,1472,40,1536) \
STD128_K(56,1664) \
BOTH_128(60,1728,48,1792) \
STD128_K(64,1920) \
STD128_K(68,1984)

static __attribute__((noinline)) void run_bp_128_store(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 2; ++jb) {
        const float *at = A128, *as = A128 + 14;
        const float *bp = Bp + jb * BP_STRIDE;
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
            "addq $512, %[at]\n\t" "addq $512, %[as]\n\t" "subq $0, %[bp]\n\t" "addq $16, %[xp]\n\t"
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
    for (int jb = 0; jb < 2; ++jb) {
        const float *at = A128, *as = A128 + 14;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        float *dp=cp+32*ldc,*sp=save+jb*16;
        ptrdiff_t icnt = 8, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE
            "vmovups %%ymm0, 0(%[sp])\n\t"
            "vaddps 128(%[cp]), %%ymm0, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 128(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[cp])\n\t"
            "vmovups %%ymm1, 32(%[sp])\n\t"
            "vaddps 160(%[cp]), %%ymm1, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 160(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "vmovups %%ymm2, 128(%[sp])\n\t"
            "vaddps 128(%[cp]), %%ymm2, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 128(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[cp])\n\t"
            "vmovups %%ymm3, 160(%[sp])\n\t"
            "vaddps 160(%[cp]), %%ymm3, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 160(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "vmovups %%ymm4, 256(%[sp])\n\t"
            "vaddps 128(%[cp]), %%ymm4, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 128(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[cp])\n\t"
            "vmovups %%ymm5, 288(%[sp])\n\t"
            "vaddps 160(%[cp]), %%ymm5, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 160(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "vmovups %%ymm6, 384(%[sp])\n\t"
            "vaddps 128(%[cp]), %%ymm6, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 128(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[cp])\n\t"
            "vmovups %%ymm7, 416(%[sp])\n\t"
            "vaddps 160(%[cp]), %%ymm7, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 160(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "addq $512, %[sp]\n\t"
            "addq $512, %[at]\n\t" "addq $512, %[as]\n\t" "subq $0, %[bp]\n\t" "addq $16, %[xp]\n\t"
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
    for (int jb = 0; jb < 2; ++jb) {
        const float *at = A128, *as = A128 + 14;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 8, gcnt = 0;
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
            "addq $512, %[at]\n\t" "addq $512, %[as]\n\t" "subq $0, %[bp]\n\t" "addq $16, %[xp]\n\t"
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
    for (int jb = 0; jb < 2; ++jb) {
        const float *at = A128, *as = A128 + 14;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        const float *xsrc = X128 + jb * 16;
        ptrdiff_t icnt = 8, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE
            "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps  128(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  160(%[x]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 256(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 288(%[x]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 384(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 416(%[x]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $512, %[x]\n\t"
            "addq $512, %[at]\n\t" "addq $512, %[as]\n\t" "subq $0, %[bp]\n\t" "addq $16, %[xp]\n\t"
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
    for(int i=0;i<32;++i){
        for(int k=0;k<32;k+=8){__m256 v=_mm256_loadu_ps(x+i*ldx+k);
            _mm256_store_ps(dst+i*32+k,v);}
        float xsum=0;for(int k=0;k<14;k+=2)xsum+=dst[i*32+k]*dst[i*32+k+1];xi[i]=xsum;
    }
}
static __attribute__((noinline)) void mat_add_128_xi(const float *x,int ldx,const float *y,int ldy,float *dst,float *xi){
    for(int i=0;i<32;++i){
        for(int k=0;k<32;k+=8){__m256 v=_mm256_loadu_ps(x+i*ldx+k);
            v=v+_mm256_loadu_ps(y+i*ldy+k);
            _mm256_store_ps(dst+i*32+k,v);}
        float xsum=0;for(int k=0;k<14;k+=2)xsum+=dst[i*32+k]*dst[i*32+k+1];xi[i]=xsum;
    }
}
static __attribute__((noinline)) void mat_sub_128_xi(const float *x,int ldx,const float *y,int ldy,float *dst,float *xi){
    for(int i=0;i<32;++i){
        for(int k=0;k<32;k+=8){__m256 v=_mm256_loadu_ps(x+i*ldx+k);
            v=v-_mm256_loadu_ps(y+i*ldy+k);
            _mm256_store_ps(dst+i*32+k,v);}
        float xsum=0;for(int k=0;k<14;k+=2)xsum+=dst[i*32+k]*dst[i*32+k+1];xi[i]=xsum;
    }
}
static __attribute__((noinline)) void pack_B_128_eta(const float *X,int ldx,float *Bp,float *neg_eta) {
 for(int j=0;j<32;j+=16) {
    float *dst=Bp+j/16*BP_STRIDE;
    __m256 e00=_mm256_setzero_ps(),e01=e00;
    for(int g=0;g<3;++g,dst+=144) {
        {
            __m256 v0=_mm256_loadu_ps(X+(14+5*g)*ldx+j+0); _mm256_store_ps(dst+0,v0);
            __m256 v1=_mm256_loadu_ps(X+(14+5*g)*ldx+j+8); _mm256_store_ps(dst+8,v1);
        }
        {
            __m256 v0=_mm256_loadu_ps(X+(15+5*g)*ldx+j+0); _mm256_store_ps(dst+16,v0);
            __m256 v1=_mm256_loadu_ps(X+(15+5*g)*ldx+j+8); _mm256_store_ps(dst+24,v1);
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
            __m256 v0=_mm256_loadu_ps(X+(16+5*g)*ldx+j+0); _mm256_store_ps(dst+64,v0);
            __m256 v1=_mm256_loadu_ps(X+(16+5*g)*ldx+j+8); _mm256_store_ps(dst+72,v1);
        }
        {
            __m256 v0=_mm256_loadu_ps(X+(17+5*g)*ldx+j+0); _mm256_store_ps(dst+80,v0);
            __m256 v1=_mm256_loadu_ps(X+(17+5*g)*ldx+j+8); _mm256_store_ps(dst+88,v1);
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
            __m256 v0=_mm256_loadu_ps(X+(18+5*g)*ldx+j+0); _mm256_store_ps(dst+128,v0);
            __m256 v1=_mm256_loadu_ps(X+(18+5*g)*ldx+j+8); _mm256_store_ps(dst+136,v1);
        }
    }
    {
        __m256 v0=_mm256_loadu_ps(X+(29)*ldx+j+0); _mm256_store_ps(dst+0,v0);
        __m256 v1=_mm256_loadu_ps(X+(29)*ldx+j+8); _mm256_store_ps(dst+8,v1);
    }
    {
        __m256 v0=_mm256_loadu_ps(X+(12)*ldx+j+0); _mm256_store_ps(dst+16,v0);
        __m256 v1=_mm256_loadu_ps(X+(12)*ldx+j+8); _mm256_store_ps(dst+24,v1);
    }
    {
        __m256 v0=_mm256_loadu_ps(X+(13)*ldx+j+0); _mm256_store_ps(dst+32,v0);
        __m256 v1=_mm256_loadu_ps(X+(13)*ldx+j+8); _mm256_store_ps(dst+40,v1);
        e00=_mm256_fnmadd_ps(_mm256_load_ps(dst+16),v0,e00); e01=_mm256_fnmadd_ps(_mm256_load_ps(dst+24),v1,e01);
    }
    {
        __m256 v0=_mm256_loadu_ps(X+(30)*ldx+j+0); _mm256_store_ps(dst+48,v0);
        __m256 v1=_mm256_loadu_ps(X+(30)*ldx+j+8); _mm256_store_ps(dst+56,v1);
    }
    {
        __m256 v0=_mm256_loadu_ps(X+(31)*ldx+j+0); _mm256_store_ps(dst+64,v0);
        __m256 v1=_mm256_loadu_ps(X+(31)*ldx+j+8); _mm256_store_ps(dst+72,v1);
    }
    _mm256_store_ps(neg_eta+j+0,e00);
    _mm256_store_ps(neg_eta+j+8,e01);
 }
}
static __attribute__((noinline)) void sub_packB_128_eta(const float *X,int ldx,const float *Y,int ldy,float *Bp,float *neg_eta) {
 for(int j=0;j<32;j+=16) {
    float *dst=Bp+j/16*BP_STRIDE;
    __m256 e00=_mm256_setzero_ps(),e01=e00;
    for(int g=0;g<3;++g,dst+=144) {
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(14+5*g)*ldx+j+0),_mm256_loadu_ps(Y+(14+5*g)*ldy+j+0)); _mm256_store_ps(dst+0,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(14+5*g)*ldx+j+8),_mm256_loadu_ps(Y+(14+5*g)*ldy+j+8)); _mm256_store_ps(dst+8,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(15+5*g)*ldx+j+0),_mm256_loadu_ps(Y+(15+5*g)*ldy+j+0)); _mm256_store_ps(dst+16,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(15+5*g)*ldx+j+8),_mm256_loadu_ps(Y+(15+5*g)*ldy+j+8)); _mm256_store_ps(dst+24,v1);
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
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(16+5*g)*ldx+j+0),_mm256_loadu_ps(Y+(16+5*g)*ldy+j+0)); _mm256_store_ps(dst+64,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(16+5*g)*ldx+j+8),_mm256_loadu_ps(Y+(16+5*g)*ldy+j+8)); _mm256_store_ps(dst+72,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(17+5*g)*ldx+j+0),_mm256_loadu_ps(Y+(17+5*g)*ldy+j+0)); _mm256_store_ps(dst+80,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(17+5*g)*ldx+j+8),_mm256_loadu_ps(Y+(17+5*g)*ldy+j+8)); _mm256_store_ps(dst+88,v1);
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
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(18+5*g)*ldx+j+0),_mm256_loadu_ps(Y+(18+5*g)*ldy+j+0)); _mm256_store_ps(dst+128,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(18+5*g)*ldx+j+8),_mm256_loadu_ps(Y+(18+5*g)*ldy+j+8)); _mm256_store_ps(dst+136,v1);
        }
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(29)*ldx+j+0),_mm256_loadu_ps(Y+(29)*ldy+j+0)); _mm256_store_ps(dst+0,v0);
        __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(29)*ldx+j+8),_mm256_loadu_ps(Y+(29)*ldy+j+8)); _mm256_store_ps(dst+8,v1);
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(12)*ldx+j+0),_mm256_loadu_ps(Y+(12)*ldy+j+0)); _mm256_store_ps(dst+16,v0);
        __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(12)*ldx+j+8),_mm256_loadu_ps(Y+(12)*ldy+j+8)); _mm256_store_ps(dst+24,v1);
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(13)*ldx+j+0),_mm256_loadu_ps(Y+(13)*ldy+j+0)); _mm256_store_ps(dst+32,v0);
        __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(13)*ldx+j+8),_mm256_loadu_ps(Y+(13)*ldy+j+8)); _mm256_store_ps(dst+40,v1);
        e00=_mm256_fnmadd_ps(_mm256_load_ps(dst+16),v0,e00); e01=_mm256_fnmadd_ps(_mm256_load_ps(dst+24),v1,e01);
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(30)*ldx+j+0),_mm256_loadu_ps(Y+(30)*ldy+j+0)); _mm256_store_ps(dst+48,v0);
        __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(30)*ldx+j+8),_mm256_loadu_ps(Y+(30)*ldy+j+8)); _mm256_store_ps(dst+56,v1);
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(31)*ldx+j+0),_mm256_loadu_ps(Y+(31)*ldy+j+0)); _mm256_store_ps(dst+64,v0);
        __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(31)*ldx+j+8),_mm256_loadu_ps(Y+(31)*ldy+j+8)); _mm256_store_ps(dst+72,v1);
    }
    _mm256_store_ps(neg_eta+j+0,e00);
    _mm256_store_ps(neg_eta+j+8,e01);
 }
}
static __attribute__((noinline)) void sub_row_minus_packed_128_eta(const float *X,int ldx,float *Bp,float *neg_eta) {
 for(int j=0;j<32;j+=16) {
    float *dst=Bp+j/16*BP_STRIDE;
    __m256 e00=_mm256_setzero_ps(),e01=e00;
    for(int g=0;g<3;++g,dst+=144) {
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(14+5*g)*ldx+j+0),_mm256_load_ps(dst+0)); _mm256_store_ps(dst+0,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(14+5*g)*ldx+j+8),_mm256_load_ps(dst+8)); _mm256_store_ps(dst+8,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(15+5*g)*ldx+j+0),_mm256_load_ps(dst+16)); _mm256_store_ps(dst+16,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(15+5*g)*ldx+j+8),_mm256_load_ps(dst+24)); _mm256_store_ps(dst+24,v1);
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
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(16+5*g)*ldx+j+0),_mm256_load_ps(dst+64)); _mm256_store_ps(dst+64,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(16+5*g)*ldx+j+8),_mm256_load_ps(dst+72)); _mm256_store_ps(dst+72,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(17+5*g)*ldx+j+0),_mm256_load_ps(dst+80)); _mm256_store_ps(dst+80,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(17+5*g)*ldx+j+8),_mm256_load_ps(dst+88)); _mm256_store_ps(dst+88,v1);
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
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(18+5*g)*ldx+j+0),_mm256_load_ps(dst+128)); _mm256_store_ps(dst+128,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(18+5*g)*ldx+j+8),_mm256_load_ps(dst+136)); _mm256_store_ps(dst+136,v1);
        }
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(29)*ldx+j+0),_mm256_load_ps(dst+0)); _mm256_store_ps(dst+0,v0);
        __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(29)*ldx+j+8),_mm256_load_ps(dst+8)); _mm256_store_ps(dst+8,v1);
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(12)*ldx+j+0),_mm256_load_ps(dst+16)); _mm256_store_ps(dst+16,v0);
        __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(12)*ldx+j+8),_mm256_load_ps(dst+24)); _mm256_store_ps(dst+24,v1);
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(13)*ldx+j+0),_mm256_load_ps(dst+32)); _mm256_store_ps(dst+32,v0);
        __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(13)*ldx+j+8),_mm256_load_ps(dst+40)); _mm256_store_ps(dst+40,v1);
        e00=_mm256_fnmadd_ps(_mm256_load_ps(dst+16),v0,e00); e01=_mm256_fnmadd_ps(_mm256_load_ps(dst+24),v1,e01);
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(30)*ldx+j+0),_mm256_load_ps(dst+48)); _mm256_store_ps(dst+48,v0);
        __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(30)*ldx+j+8),_mm256_load_ps(dst+56)); _mm256_store_ps(dst+56,v1);
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(X+(31)*ldx+j+0),_mm256_load_ps(dst+64)); _mm256_store_ps(dst+64,v0);
        __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(X+(31)*ldx+j+8),_mm256_load_ps(dst+72)); _mm256_store_ps(dst+72,v1);
    }
    _mm256_store_ps(neg_eta+j+0,e00);
    _mm256_store_ps(neg_eta+j+8,e01);
 }
}
static __attribute__((noinline)) void sub_packed_minus_row_128_eta(float *Bp,const float *Y,int ldy,float *neg_eta) {
 for(int j=0;j<32;j+=16) {
    float *dst=Bp+j/16*BP_STRIDE;
    __m256 e00=_mm256_setzero_ps(),e01=e00;
    for(int g=0;g<3;++g,dst+=144) {
        {
            __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+0),_mm256_loadu_ps(Y+(14+5*g)*ldy+j+0)); _mm256_store_ps(dst+0,v0);
            __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+8),_mm256_loadu_ps(Y+(14+5*g)*ldy+j+8)); _mm256_store_ps(dst+8,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+16),_mm256_loadu_ps(Y+(15+5*g)*ldy+j+0)); _mm256_store_ps(dst+16,v0);
            __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+24),_mm256_loadu_ps(Y+(15+5*g)*ldy+j+8)); _mm256_store_ps(dst+24,v1);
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
            __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+64),_mm256_loadu_ps(Y+(16+5*g)*ldy+j+0)); _mm256_store_ps(dst+64,v0);
            __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+72),_mm256_loadu_ps(Y+(16+5*g)*ldy+j+8)); _mm256_store_ps(dst+72,v1);
        }
        {
            __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+80),_mm256_loadu_ps(Y+(17+5*g)*ldy+j+0)); _mm256_store_ps(dst+80,v0);
            __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+88),_mm256_loadu_ps(Y+(17+5*g)*ldy+j+8)); _mm256_store_ps(dst+88,v1);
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
            __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+128),_mm256_loadu_ps(Y+(18+5*g)*ldy+j+0)); _mm256_store_ps(dst+128,v0);
            __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+136),_mm256_loadu_ps(Y+(18+5*g)*ldy+j+8)); _mm256_store_ps(dst+136,v1);
        }
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+0),_mm256_loadu_ps(Y+(29)*ldy+j+0)); _mm256_store_ps(dst+0,v0);
        __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+8),_mm256_loadu_ps(Y+(29)*ldy+j+8)); _mm256_store_ps(dst+8,v1);
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+16),_mm256_loadu_ps(Y+(12)*ldy+j+0)); _mm256_store_ps(dst+16,v0);
        __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+24),_mm256_loadu_ps(Y+(12)*ldy+j+8)); _mm256_store_ps(dst+24,v1);
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+32),_mm256_loadu_ps(Y+(13)*ldy+j+0)); _mm256_store_ps(dst+32,v0);
        __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+40),_mm256_loadu_ps(Y+(13)*ldy+j+8)); _mm256_store_ps(dst+40,v1);
        e00=_mm256_fnmadd_ps(_mm256_load_ps(dst+16),v0,e00); e01=_mm256_fnmadd_ps(_mm256_load_ps(dst+24),v1,e01);
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+48),_mm256_loadu_ps(Y+(30)*ldy+j+0)); _mm256_store_ps(dst+48,v0);
        __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+56),_mm256_loadu_ps(Y+(30)*ldy+j+8)); _mm256_store_ps(dst+56,v1);
    }
    {
        __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+64),_mm256_loadu_ps(Y+(31)*ldy+j+0)); _mm256_store_ps(dst+64,v0);
        __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+72),_mm256_loadu_ps(Y+(31)*ldy+j+8)); _mm256_store_ps(dst+72,v1);
    }
    _mm256_store_ps(neg_eta+j+0,e00);
    _mm256_store_ps(neg_eta+j+8,e01);
 }
}
#define STD128_K_v64(oa, ob) \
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

        #define TRK128_ROW_v64(ro, oa, c0, c1) \
            "vbroadcastss " #ro "+" #oa "(%[at]),   %%ymm12\n\t" \
            "vbroadcastss " #ro "+" #oa "+4(%[at]), %%ymm13\n\t" \
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
            "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
            "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
            "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
            "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
            "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

        #define TRK128_PAIR_v64(oa, ob) \
            "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
            "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
            "vmovaps " #ob "+64(%[bp]), %%ymm10\n\t" \
            "vmovaps " #ob "+96(%[bp]), %%ymm11\n\t" \
            TRK128_ROW_v64(   0, oa, "ymm0", "ymm1") \
            TRK128_ROW_v64( 256, oa, "ymm2", "ymm3") \
            TRK128_ROW_v64(512, oa, "ymm4", "ymm5") \
            TRK128_ROW_v64(768, oa, "ymm6", "ymm7")

#define BOTH_128_v64(sa,so,pa,po) \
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
            TRK128_ROW_v64(   0, pa, "ymm0", "ymm1") \
            TRK128_ROW_v64( 256, pa, "ymm2", "ymm3") \
            TRK128_ROW_v64(512, pa, "ymm4", "ymm5") \
            TRK128_ROW_v64(768, pa, "ymm6", "ymm7")


#define MIX128_CORE_v64 \
"movq $3, %[gcnt]\n\t" \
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
STD128_K_v64(0,0) \
BOTH_128_v64(4,64,0,128) \
STD128_K_v64(8,256) \
BOTH_128_v64(12,320,8,384) \
STD128_K_v64(16,512) \
STD128_K_v64(20,576) \
BOTH_128_v64(24,640,16,704) \
STD128_K_v64(28,832) \
BOTH_128_v64(32,896,24,960) \
STD128_K_v64(36,1088) \
STD128_K_v64(40,1152) \
BOTH_128_v64(44,1216,32,1280) \
STD128_K_v64(48,1408) \
BOTH_128_v64(52,1472,40,1536) \
STD128_K_v64(56,1664) \
BOTH_128_v64(60,1728,48,1792) \
STD128_K_v64(64,1920) \
STD128_K_v64(68,1984)

static __attribute__((noinline)) void recover_tiles_v64(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,float * restrict save,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 2; ++jb) {
        const float *at = A128, *as = A128 + 14;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        float *dp=cp+32*ldc,*sp=save+jb*16;
        ptrdiff_t icnt = 8, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v64
            "vmovups %%ymm0, 0(%[sp])\n\t"
            "vaddps 128(%[cp]), %%ymm0, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 128(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[cp])\n\t"
            "vmovups %%ymm1, 32(%[sp])\n\t"
            "vaddps 160(%[cp]), %%ymm1, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 160(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "vmovups %%ymm2, 128(%[sp])\n\t"
            "vaddps 128(%[cp]), %%ymm2, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 128(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[cp])\n\t"
            "vmovups %%ymm3, 160(%[sp])\n\t"
            "vaddps 160(%[cp]), %%ymm3, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 160(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "vmovups %%ymm4, 256(%[sp])\n\t"
            "vaddps 128(%[cp]), %%ymm4, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 128(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[cp])\n\t"
            "vmovups %%ymm5, 288(%[sp])\n\t"
            "vaddps 160(%[cp]), %%ymm5, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 160(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "vmovups %%ymm6, 384(%[sp])\n\t"
            "vaddps 128(%[cp]), %%ymm6, %%ymm8\n\t"
            "vaddps 0(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 128(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 0(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 0(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 128(%[cp])\n\t"
            "vmovups %%ymm7, 416(%[sp])\n\t"
            "vaddps 160(%[cp]), %%ymm7, %%ymm8\n\t"
            "vaddps 32(%[dp]), %%ymm8, %%ymm9\n\t"
            "vmovups 160(%[dp]), %%ymm10\n\t"
            "vmovups %%ymm9, 32(%[dp])\n\t"
            "vaddps %%ymm9, %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[dp])\n\t"
            "vaddps %%ymm8, %%ymm10, %%ymm10\n\t"
            "vaddps 32(%[cp]), %%ymm10, %%ymm11\n\t"
            "vmovups %%ymm11, 160(%[cp])\n\t"
            "addq %[ldc], %[cp]\n\t"
            "addq %[ldc], %[dp]\n\t"
            "addq $512, %[sp]\n\t"
            "addq $1024, %[at]\n\t" "addq $1024, %[as]\n\t" "subq $0, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [dp] "+&r"(dp),[sp] "+&r"(sp), [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void run_bp_128_sub_v64(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 2; ++jb) {
        const float *at = A128, *as = A128 + 14;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 8, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v64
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
            "addq $1024, %[at]\n\t" "addq $1024, %[as]\n\t" "subq $0, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void run_bp_128_addx_v64(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta, const float * restrict X128)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 2; ++jb) {
        const float *at = A128, *as = A128 + 14;
        const float *bp = Bp + jb * BP_STRIDE;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        const float *xsrc = X128 + jb * 16;
        ptrdiff_t icnt = 8, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v64
            "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps  128(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  160(%[x]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 256(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 288(%[x]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 384(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 416(%[x]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $512, %[x]\n\t"
            "addq $1024, %[at]\n\t" "addq $1024, %[as]\n\t" "subq $0, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+&r"(at), [as] "+&r"(as), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [x] "+&r"(xsrc), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void view_sum(const float *a,int lda,float *xi) {
    for(int i=0;i<32;i+=4) {
        const float *b=a+i*lda; __m256 s01=_mm256_setzero_ps(),s23=s01;
        for(int k=0;k<8;k+=8) {
            __m256 a0=_mm256_loadu_ps(b+k),a1=_mm256_loadu_ps(b+lda+k),a2=_mm256_loadu_ps(b+2*lda+k),a3=_mm256_loadu_ps(b+3*lda+k);
            s01=_mm256_fmadd_ps(_mm256_shuffle_ps(a0,a1,0x88),_mm256_shuffle_ps(a0,a1,0xdd),s01);
            s23=_mm256_fmadd_ps(_mm256_shuffle_ps(a2,a3,0x88),_mm256_shuffle_ps(a2,a3,0xdd),s23);
        }
        __m128 a01=_mm_add_ps(_mm256_castps256_ps128(s01),_mm256_extractf128_ps(s01,1)),a23=_mm_add_ps(_mm256_castps256_ps128(s23),_mm256_extractf128_ps(s23,1));
        _mm_store_ps(xi+i,_mm_add_ps(_mm_shuffle_ps(a01,a23,0x88),_mm_shuffle_ps(a01,a23,0xdd)));
        for(int r=0;r<4;++r) for(int k=8;k<14;k+=2) xi[i+r]+=b[r*lda+k]*b[r*lda+k+1];
    }
}
static __attribute__((noinline)) void strassen_64(
    const float * restrict A, int lda, const float * restrict B, int ldb, float * restrict C, int ldc)
{
    const float *A11 = A, *A12 = A + 32, *A21 = A + (size_t)32 * lda, *A22 = A21 + 32;
    const float *B11 = B, *B12 = B + 32, *B21 = B + (size_t)32 * ldb, *B22 = B21 + 32;
    float *C11 = C, *C12 = C + 32, *C21 = C + (size_t)32 * ldc, *C22 = C21 + 32;

    mat_sub_128_xi(A11, lda, A21, lda, ws.Xb1, ws.xi);
    sub_packB_128_eta(B22, ldb, B12, ldb, ws.Yb1, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Yb1, C21, ldc, ws.xi, ws.neg_eta);

    mat_add_128_xi(A21, lda, A22, lda, ws.Xb1, ws.xi);
    sub_packB_128_eta(B12, ldb, B11, ldb, ws.Yb1, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Yb1, C22, ldc, ws.xi, ws.neg_eta);

    mat_sub_128_xi(ws.Xb1, 32, A11, lda, ws.Xb1, ws.xi);
    sub_row_minus_packed_128_eta(B22, ldb, ws.Yb1, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Yb1, C12, ldc, ws.xi, ws.neg_eta);

    mat_sub_128_xi(A12, lda, ws.Xb1, 32, ws.Xb1, ws.xi);
    pack_B_128_eta(B22, ldb, ws.Bp128, ws.neg_eta);
    run_bp_128_store(ws.Xb1, ws.Bp128, C11, ldc, ws.xi, ws.neg_eta);

    view_sum(A11,lda,ws.xi);
    pack_B_128_eta(B11, ldb, ws.Bp128, ws.neg_eta);
    recover_tiles_v64(A11,ws.Bp128,C,ldc,ws.Xb1,ws.xi,ws.neg_eta);
    view_sum(A22,lda,ws.xi);
    sub_packed_minus_row_128_eta(ws.Yb1, B21, ldb, ws.neg_eta);
    run_bp_128_sub_v64(A22, ws.Yb1, C21, ldc, ws.xi, ws.neg_eta);

    view_sum(A12,lda,ws.xi);
    pack_B_128_eta(B21, ldb, ws.Bp128, ws.neg_eta);
    run_bp_128_addx_v64(A12, ws.Bp128, C11, ldc, ws.xi, ws.neg_eta, ws.Xb1);
}


#endif
void challenge_gemm(const float *restrict a,const float *restrict b,float *restrict c,int m,int n,int k){
#if defined(__AVX2__) && defined(__FMA__)
    if (m==64 && n==64 && k==64){ strassen_64(a,64,b,64,c,64); return; }
#endif
    gemm_fallback(a,b,c,m,n,k);
}
