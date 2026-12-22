/* Reads unmodified A quadrants at their native stride, removing three temporary copies per 256 block. */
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

#define BP_STRIDE (128 * 16 + 16)

static struct {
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
    "movq $10, %[gcnt]\n\t" \
    ".p2align 5\n\t" \
    "1:\n\t" \
    STD128_K( 0, -128) TRK128_PAIR( 0,  -64) \
    STD128_K( 4,   64) TRK128_PAIR( 8,  128) \
    STD128_K( 8,  256) TRK128_PAIR(16,  320) \
    STD128_K(12,  448) TRK128_PAIR(24,  512) \
    "addq $32,  %[at]\n\t" \
    "addq $16,  %[as]\n\t" \
    "addq $768, %[bp]\n\t" \
    "decq %[gcnt]\n\t" \
    "jnz 1b\n\t" \
    STD128_K( 0, -128) \
    TRK128_PAIR(0, -64) \
    STD128_K( 4,   64) \
    TRK128_PAIR(8, 128) \
    STD128_K( 8,  256) \
    STD128_K(12,  320)

static __attribute__((noinline)) void run_bp_128_store(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *at = A128, *as = A128 + 84;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $1728, %[at]\n\t" "addq $1888, %[as]\n\t" "subq $7680, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [cp] "+r"(cp), [xp] "+r"(xp), [icnt] "+r"(icnt), [gcnt] "+r"(gcnt)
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
    for (int jb = 0; jb < 8; ++jb) {
        const float *at = A128, *as = A128 + 84;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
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
            "addq $1728, %[at]\n\t" "addq $1888, %[as]\n\t" "subq $7680, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [cp] "+r"(cp), [xp] "+r"(xp), [icnt] "+r"(icnt), [gcnt] "+r"(gcnt)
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
    for (int jb = 0; jb < 8; ++jb) {
        const float *at = A128, *as = A128 + 84;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        const float *xsrc = X128 + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE
            "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps  512(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  544(%[x]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 1024(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 1056(%[x]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 1536(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 1568(%[x]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $2048, %[x]\n\t"
            "addq $1728, %[at]\n\t" "addq $1888, %[as]\n\t" "subq $7680, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [cp] "+r"(cp), [xp] "+r"(xp), [x] "+r"(xsrc), [icnt] "+r"(icnt), [gcnt] "+r"(gcnt)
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
    for(int i=0;i<128;i+=4) {
        __m256 p01=_mm256_setzero_ps(), p23=p01;
        for(int k=0;k<80;k+=8) {
            __m256 v0=_mm256_loadu_ps(x+(i+0)*ldx+k); _mm256_store_ps(dst+(i+0)*128+k,v0);
            __m256 v1=_mm256_loadu_ps(x+(i+1)*ldx+k); _mm256_store_ps(dst+(i+1)*128+k,v1);
            __m256 v2=_mm256_loadu_ps(x+(i+2)*ldx+k); _mm256_store_ps(dst+(i+2)*128+k,v2);
            __m256 v3=_mm256_loadu_ps(x+(i+3)*ldx+k); _mm256_store_ps(dst+(i+3)*128+k,v3);
            p01=_mm256_fmadd_ps(_mm256_shuffle_ps(v0,v1,0x88),_mm256_shuffle_ps(v0,v1,0xDD),p01);
            p23=_mm256_fmadd_ps(_mm256_shuffle_ps(v2,v3,0x88),_mm256_shuffle_ps(v2,v3,0xDD),p23);
        }
        for(int r=0;r<4;++r) for(int k=80;k<128;k+=8) {
            _mm256_store_ps(dst+(i+r)*128+k,_mm256_loadu_ps(x+(i+r)*ldx+k));
        }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
    __m128 t0 = _mm_load_ps(dst+i*128 +   0 + 80), t1 = _mm_load_ps(dst+i*128 + 128 + 80);
    __m128 t2 = _mm_load_ps(dst+i*128 + 256 + 80), t3 = _mm_load_ps(dst+i*128 + 384 + 80);
    s01 = _mm_fmadd_ps(_mm_shuffle_ps(t0, t1, 0x88), _mm_shuffle_ps(t0, t1, 0xDD), s01);
    s23 = _mm_fmadd_ps(_mm_shuffle_ps(t2, t3, 0x88), _mm_shuffle_ps(t2, t3, 0xDD), s23);
    _mm_store_ps(xi+i, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
    }
}
static __attribute__((noinline)) void mat_add_128_xi(const float *x,int ldx,const float *y,int ldy,float *dst,float *xi){
    for(int i=0;i<128;i+=4) {
        __m256 p01=_mm256_setzero_ps(), p23=p01;
        for(int k=0;k<80;k+=8) {
            __m256 v0=_mm256_add_ps(_mm256_loadu_ps(x+(i+0)*ldx+k),_mm256_loadu_ps(y+(i+0)*ldy+k)); _mm256_store_ps(dst+(i+0)*128+k,v0);
            __m256 v1=_mm256_add_ps(_mm256_loadu_ps(x+(i+1)*ldx+k),_mm256_loadu_ps(y+(i+1)*ldy+k)); _mm256_store_ps(dst+(i+1)*128+k,v1);
            __m256 v2=_mm256_add_ps(_mm256_loadu_ps(x+(i+2)*ldx+k),_mm256_loadu_ps(y+(i+2)*ldy+k)); _mm256_store_ps(dst+(i+2)*128+k,v2);
            __m256 v3=_mm256_add_ps(_mm256_loadu_ps(x+(i+3)*ldx+k),_mm256_loadu_ps(y+(i+3)*ldy+k)); _mm256_store_ps(dst+(i+3)*128+k,v3);
            p01=_mm256_fmadd_ps(_mm256_shuffle_ps(v0,v1,0x88),_mm256_shuffle_ps(v0,v1,0xDD),p01);
            p23=_mm256_fmadd_ps(_mm256_shuffle_ps(v2,v3,0x88),_mm256_shuffle_ps(v2,v3,0xDD),p23);
        }
        for(int r=0;r<4;++r) for(int k=80;k<128;k+=8) {
            _mm256_store_ps(dst+(i+r)*128+k,_mm256_add_ps(_mm256_loadu_ps(x+(i+r)*ldx+k),_mm256_loadu_ps(y+(i+r)*ldy+k)));
        }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
    __m128 t0 = _mm_load_ps(dst+i*128 +   0 + 80), t1 = _mm_load_ps(dst+i*128 + 128 + 80);
    __m128 t2 = _mm_load_ps(dst+i*128 + 256 + 80), t3 = _mm_load_ps(dst+i*128 + 384 + 80);
    s01 = _mm_fmadd_ps(_mm_shuffle_ps(t0, t1, 0x88), _mm_shuffle_ps(t0, t1, 0xDD), s01);
    s23 = _mm_fmadd_ps(_mm_shuffle_ps(t2, t3, 0x88), _mm_shuffle_ps(t2, t3, 0xDD), s23);
    _mm_store_ps(xi+i, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
    }
}
static __attribute__((noinline)) void mat_sub_128_xi(const float *x,int ldx,const float *y,int ldy,float *dst,float *xi){
    for(int i=0;i<128;i+=4) {
        __m256 p01=_mm256_setzero_ps(), p23=p01;
        for(int k=0;k<80;k+=8) {
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(x+(i+0)*ldx+k),_mm256_loadu_ps(y+(i+0)*ldy+k)); _mm256_store_ps(dst+(i+0)*128+k,v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(x+(i+1)*ldx+k),_mm256_loadu_ps(y+(i+1)*ldy+k)); _mm256_store_ps(dst+(i+1)*128+k,v1);
            __m256 v2=_mm256_sub_ps(_mm256_loadu_ps(x+(i+2)*ldx+k),_mm256_loadu_ps(y+(i+2)*ldy+k)); _mm256_store_ps(dst+(i+2)*128+k,v2);
            __m256 v3=_mm256_sub_ps(_mm256_loadu_ps(x+(i+3)*ldx+k),_mm256_loadu_ps(y+(i+3)*ldy+k)); _mm256_store_ps(dst+(i+3)*128+k,v3);
            p01=_mm256_fmadd_ps(_mm256_shuffle_ps(v0,v1,0x88),_mm256_shuffle_ps(v0,v1,0xDD),p01);
            p23=_mm256_fmadd_ps(_mm256_shuffle_ps(v2,v3,0x88),_mm256_shuffle_ps(v2,v3,0xDD),p23);
        }
        for(int r=0;r<4;++r) for(int k=80;k<128;k+=8) {
            _mm256_store_ps(dst+(i+r)*128+k,_mm256_sub_ps(_mm256_loadu_ps(x+(i+r)*ldx+k),_mm256_loadu_ps(y+(i+r)*ldy+k)));
        }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
    __m128 t0 = _mm_load_ps(dst+i*128 +   0 + 80), t1 = _mm_load_ps(dst+i*128 + 128 + 80);
    __m128 t2 = _mm_load_ps(dst+i*128 + 256 + 80), t3 = _mm_load_ps(dst+i*128 + 384 + 80);
    s01 = _mm_fmadd_ps(_mm_shuffle_ps(t0, t1, 0x88), _mm_shuffle_ps(t0, t1, 0xDD), s01);
    s23 = _mm_fmadd_ps(_mm_shuffle_ps(t2, t3, 0x88), _mm_shuffle_ps(t2, t3, 0xDD), s23);
    _mm_store_ps(xi+i, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
    }
}
static __attribute__((noinline)) void pack_B_128_eta(const float * restrict B, int ldb, float * restrict Bp, float * restrict neg_eta) {
    __m256 z = _mm256_setzero_ps();
    for (int jb = 0; jb < 8; ++jb) {
        const float *bt = B + jb * 16;
        const float *bs = B + (size_t)84 * ldb + jb * 16;
        float *dst = Bp + jb * BP_STRIDE;
        __m256 e0 = z, e1 = z;
        for (int g = 0; g < 20; ++g) {
            _mm256_store_ps(dst +  0, _mm256_loadu_ps(bs + 0));
            _mm256_store_ps(dst +  8, _mm256_loadu_ps(bs + 8));
            __m256 u0 = _mm256_loadu_ps(bt + 0), u1 = _mm256_loadu_ps(bt + 8);
            __m256 v0 = _mm256_loadu_ps(bt + ldb + 0), v1 = _mm256_loadu_ps(bt + ldb + 8);
            _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
            _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            _mm256_store_ps(dst + 48, _mm256_loadu_ps(bs + ldb + 0));
            _mm256_store_ps(dst + 56, _mm256_loadu_ps(bs + ldb + 8));
            u0 = _mm256_loadu_ps(bt + 2 * ldb + 0); u1 = _mm256_loadu_ps(bt + 2 * ldb + 8);
            v0 = _mm256_loadu_ps(bt + 3 * ldb + 0); v1 = _mm256_loadu_ps(bt + 3 * ldb + 8);
            _mm256_store_ps(dst + 64, u0); _mm256_store_ps(dst + 72, u1);
            _mm256_store_ps(dst + 80, v0); _mm256_store_ps(dst + 88, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            bt += 4 * ldb; bs += 2 * ldb; dst += 96;
        }
        _mm256_store_ps(dst +  0, _mm256_loadu_ps(bs + 0));
        _mm256_store_ps(dst +  8, _mm256_loadu_ps(bs + 8));
        __m256 u0 = _mm256_loadu_ps(bt + 0), u1 = _mm256_loadu_ps(bt + 8);
        __m256 v0 = _mm256_loadu_ps(bt + ldb + 0), v1 = _mm256_loadu_ps(bt + ldb + 8);
        _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
        _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
        _mm256_store_ps(dst + 48, _mm256_loadu_ps(bs + ldb + 0));
        _mm256_store_ps(dst + 56, _mm256_loadu_ps(bs + ldb + 8));
        u0 = _mm256_loadu_ps(bt + 2 * ldb + 0); u1 = _mm256_loadu_ps(bt + 2 * ldb + 8);
        v0 = _mm256_loadu_ps(bt + 3 * ldb + 0); v1 = _mm256_loadu_ps(bt + 3 * ldb + 8);
        _mm256_store_ps(dst + 64, u0); _mm256_store_ps(dst + 72, u1);
        _mm256_store_ps(dst + 80, v0); _mm256_store_ps(dst + 88, v1);
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
        _mm256_store_ps(dst +  96, _mm256_loadu_ps(bs + 2 * ldb + 0));
        _mm256_store_ps(dst + 104, _mm256_loadu_ps(bs + 2 * ldb + 8));
        _mm256_store_ps(dst + 112, _mm256_loadu_ps(bs + 3 * ldb + 0));
        _mm256_store_ps(dst + 120, _mm256_loadu_ps(bs + 3 * ldb + 8));
        _mm256_store_ps(neg_eta + jb * 16 + 0, _mm256_sub_ps(z, e0));
        _mm256_store_ps(neg_eta + jb * 16 + 8, _mm256_sub_ps(z, e1));
    }
}

static __attribute__((noinline)) void sub_packB_128_eta(
    const float * restrict X, int ldx, const float * restrict Y, int ldy,
    float * restrict Bp, float * restrict neg_eta)
{
    __m256 z = _mm256_setzero_ps();
    for (int jb = 0; jb < 8; ++jb) {
        const float *xt = X + jb * 16, *xs = X + (size_t)84 * ldx + jb * 16;
        const float *yt = Y + jb * 16, *ys = Y + (size_t)84 * ldy + jb * 16;
        float *dst = Bp + jb * BP_STRIDE;
        __m256 e0 = z, e1 = z;
        for (int g = 0; g < 20; ++g) {
            _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(xs + 0), _mm256_loadu_ps(ys + 0)));
            _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(xs + 8), _mm256_loadu_ps(ys + 8)));
            __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 0), _mm256_loadu_ps(yt + 0));
            __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 8), _mm256_loadu_ps(yt + 8));
            __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(xt + ldx + 0), _mm256_loadu_ps(yt + ldy + 0));
            __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(xt + ldx + 8), _mm256_loadu_ps(yt + ldy + 8));
            _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
            _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            _mm256_store_ps(dst + 48, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 0), _mm256_loadu_ps(ys + ldy + 0)));
            _mm256_store_ps(dst + 56, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 8), _mm256_loadu_ps(ys + ldy + 8)));
            u0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 2 * ldx + 0), _mm256_loadu_ps(yt + 2 * ldy + 0));
            u1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 2 * ldx + 8), _mm256_loadu_ps(yt + 2 * ldy + 8));
            v0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 3 * ldx + 0), _mm256_loadu_ps(yt + 3 * ldy + 0));
            v1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 3 * ldx + 8), _mm256_loadu_ps(yt + 3 * ldy + 8));
            _mm256_store_ps(dst + 64, u0); _mm256_store_ps(dst + 72, u1);
            _mm256_store_ps(dst + 80, v0); _mm256_store_ps(dst + 88, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            xt += 4 * ldx; xs += 2 * ldx; yt += 4 * ldy; ys += 2 * ldy; dst += 96;
        }
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(xs + 0), _mm256_loadu_ps(ys + 0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(xs + 8), _mm256_loadu_ps(ys + 8)));
        __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 0), _mm256_loadu_ps(yt + 0));
        __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 8), _mm256_loadu_ps(yt + 8));
        __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(xt + ldx + 0), _mm256_loadu_ps(yt + ldy + 0));
        __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(xt + ldx + 8), _mm256_loadu_ps(yt + ldy + 8));
        _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
        _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
        _mm256_store_ps(dst + 48, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 0), _mm256_loadu_ps(ys + ldy + 0)));
        _mm256_store_ps(dst + 56, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 8), _mm256_loadu_ps(ys + ldy + 8)));
        u0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 2 * ldx + 0), _mm256_loadu_ps(yt + 2 * ldy + 0));
        u1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 2 * ldx + 8), _mm256_loadu_ps(yt + 2 * ldy + 8));
        v0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 3 * ldx + 0), _mm256_loadu_ps(yt + 3 * ldy + 0));
        v1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 3 * ldx + 8), _mm256_loadu_ps(yt + 3 * ldy + 8));
        _mm256_store_ps(dst + 64, u0); _mm256_store_ps(dst + 72, u1);
        _mm256_store_ps(dst + 80, v0); _mm256_store_ps(dst + 88, v1);
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
        _mm256_store_ps(dst +  96, _mm256_sub_ps(_mm256_loadu_ps(xs + 2 * ldx + 0), _mm256_loadu_ps(ys + 2 * ldy + 0)));
        _mm256_store_ps(dst + 104, _mm256_sub_ps(_mm256_loadu_ps(xs + 2 * ldx + 8), _mm256_loadu_ps(ys + 2 * ldy + 8)));
        _mm256_store_ps(dst + 112, _mm256_sub_ps(_mm256_loadu_ps(xs + 3 * ldx + 0), _mm256_loadu_ps(ys + 3 * ldy + 0)));
        _mm256_store_ps(dst + 120, _mm256_sub_ps(_mm256_loadu_ps(xs + 3 * ldx + 8), _mm256_loadu_ps(ys + 3 * ldy + 8)));
        _mm256_store_ps(neg_eta + jb * 16 + 0, _mm256_sub_ps(z, e0));
        _mm256_store_ps(neg_eta + jb * 16 + 8, _mm256_sub_ps(z, e1));
    }
}

static __attribute__((noinline)) void sub_row_minus_packed_128_eta(
    const float * restrict X, int ldx, float * restrict Bp, float * restrict neg_eta)
{
    __m256 z = _mm256_setzero_ps();
    for (int jb = 0; jb < 8; ++jb) {
        const float *xt = X + jb * 16, *xs = X + (size_t)84 * ldx + jb * 16;
        float *dst = Bp + jb * BP_STRIDE;
        __m256 e0 = z, e1 = z;
        for (int g = 0; g < 20; ++g) {
            _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(xs + 0), _mm256_load_ps(dst +  0)));
            _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(xs + 8), _mm256_load_ps(dst +  8)));
            __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 0), _mm256_load_ps(dst + 16));
            __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 8), _mm256_load_ps(dst + 24));
            __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(xt + ldx + 0), _mm256_load_ps(dst + 32));
            __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(xt + ldx + 8), _mm256_load_ps(dst + 40));
            _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
            _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            _mm256_store_ps(dst + 48, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 0), _mm256_load_ps(dst + 48)));
            _mm256_store_ps(dst + 56, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 8), _mm256_load_ps(dst + 56)));
            u0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 2 * ldx + 0), _mm256_load_ps(dst + 64));
            u1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 2 * ldx + 8), _mm256_load_ps(dst + 72));
            v0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 3 * ldx + 0), _mm256_load_ps(dst + 80));
            v1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 3 * ldx + 8), _mm256_load_ps(dst + 88));
            _mm256_store_ps(dst + 64, u0); _mm256_store_ps(dst + 72, u1);
            _mm256_store_ps(dst + 80, v0); _mm256_store_ps(dst + 88, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            xt += 4 * ldx; xs += 2 * ldx; dst += 96;
        }
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(xs + 0), _mm256_load_ps(dst +  0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(xs + 8), _mm256_load_ps(dst +  8)));
        __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 0), _mm256_load_ps(dst + 16));
        __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 8), _mm256_load_ps(dst + 24));
        __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(xt + ldx + 0), _mm256_load_ps(dst + 32));
        __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(xt + ldx + 8), _mm256_load_ps(dst + 40));
        _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
        _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
        _mm256_store_ps(dst + 48, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 0), _mm256_load_ps(dst + 48)));
        _mm256_store_ps(dst + 56, _mm256_sub_ps(_mm256_loadu_ps(xs + ldx + 8), _mm256_load_ps(dst + 56)));
        u0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 2 * ldx + 0), _mm256_load_ps(dst + 64));
        u1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 2 * ldx + 8), _mm256_load_ps(dst + 72));
        v0 = _mm256_sub_ps(_mm256_loadu_ps(xt + 3 * ldx + 0), _mm256_load_ps(dst + 80));
        v1 = _mm256_sub_ps(_mm256_loadu_ps(xt + 3 * ldx + 8), _mm256_load_ps(dst + 88));
        _mm256_store_ps(dst + 64, u0); _mm256_store_ps(dst + 72, u1);
        _mm256_store_ps(dst + 80, v0); _mm256_store_ps(dst + 88, v1);
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
        _mm256_store_ps(dst +  96, _mm256_sub_ps(_mm256_loadu_ps(xs + 2 * ldx + 0), _mm256_load_ps(dst +  96)));
        _mm256_store_ps(dst + 104, _mm256_sub_ps(_mm256_loadu_ps(xs + 2 * ldx + 8), _mm256_load_ps(dst + 104)));
        _mm256_store_ps(dst + 112, _mm256_sub_ps(_mm256_loadu_ps(xs + 3 * ldx + 0), _mm256_load_ps(dst + 112)));
        _mm256_store_ps(dst + 120, _mm256_sub_ps(_mm256_loadu_ps(xs + 3 * ldx + 8), _mm256_load_ps(dst + 120)));
        _mm256_store_ps(neg_eta + jb * 16 + 0, _mm256_sub_ps(z, e0));
        _mm256_store_ps(neg_eta + jb * 16 + 8, _mm256_sub_ps(z, e1));
    }
}

static __attribute__((noinline)) void sub_packed_minus_row_128_eta(
    float * restrict Bp, const float * restrict Y, int ldy, float * restrict neg_eta)
{
    __m256 z = _mm256_setzero_ps();
    for (int jb = 0; jb < 8; ++jb) {
        const float *yt = Y + jb * 16, *ys = Y + (size_t)84 * ldy + jb * 16;
        float *dst = Bp + jb * BP_STRIDE;
        __m256 e0 = z, e1 = z;
        for (int g = 0; g < 20; ++g) {
            _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_load_ps(dst +  0), _mm256_loadu_ps(ys + 0)));
            _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_load_ps(dst +  8), _mm256_loadu_ps(ys + 8)));
            __m256 u0 = _mm256_sub_ps(_mm256_load_ps(dst + 16), _mm256_loadu_ps(yt + 0));
            __m256 u1 = _mm256_sub_ps(_mm256_load_ps(dst + 24), _mm256_loadu_ps(yt + 8));
            __m256 v0 = _mm256_sub_ps(_mm256_load_ps(dst + 32), _mm256_loadu_ps(yt + ldy + 0));
            __m256 v1 = _mm256_sub_ps(_mm256_load_ps(dst + 40), _mm256_loadu_ps(yt + ldy + 8));
            _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
            _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            _mm256_store_ps(dst + 48, _mm256_sub_ps(_mm256_load_ps(dst + 48), _mm256_loadu_ps(ys + ldy + 0)));
            _mm256_store_ps(dst + 56, _mm256_sub_ps(_mm256_load_ps(dst + 56), _mm256_loadu_ps(ys + ldy + 8)));
            u0 = _mm256_sub_ps(_mm256_load_ps(dst + 64), _mm256_loadu_ps(yt + 2 * ldy + 0));
            u1 = _mm256_sub_ps(_mm256_load_ps(dst + 72), _mm256_loadu_ps(yt + 2 * ldy + 8));
            v0 = _mm256_sub_ps(_mm256_load_ps(dst + 80), _mm256_loadu_ps(yt + 3 * ldy + 0));
            v1 = _mm256_sub_ps(_mm256_load_ps(dst + 88), _mm256_loadu_ps(yt + 3 * ldy + 8));
            _mm256_store_ps(dst + 64, u0); _mm256_store_ps(dst + 72, u1);
            _mm256_store_ps(dst + 80, v0); _mm256_store_ps(dst + 88, v1);
            e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
            yt += 4 * ldy; ys += 2 * ldy; dst += 96;
        }
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_load_ps(dst +  0), _mm256_loadu_ps(ys + 0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_load_ps(dst +  8), _mm256_loadu_ps(ys + 8)));
        __m256 u0 = _mm256_sub_ps(_mm256_load_ps(dst + 16), _mm256_loadu_ps(yt + 0));
        __m256 u1 = _mm256_sub_ps(_mm256_load_ps(dst + 24), _mm256_loadu_ps(yt + 8));
        __m256 v0 = _mm256_sub_ps(_mm256_load_ps(dst + 32), _mm256_loadu_ps(yt + ldy + 0));
        __m256 v1 = _mm256_sub_ps(_mm256_load_ps(dst + 40), _mm256_loadu_ps(yt + ldy + 8));
        _mm256_store_ps(dst + 16, u0); _mm256_store_ps(dst + 24, u1);
        _mm256_store_ps(dst + 32, v0); _mm256_store_ps(dst + 40, v1);
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
        _mm256_store_ps(dst + 48, _mm256_sub_ps(_mm256_load_ps(dst + 48), _mm256_loadu_ps(ys + ldy + 0)));
        _mm256_store_ps(dst + 56, _mm256_sub_ps(_mm256_load_ps(dst + 56), _mm256_loadu_ps(ys + ldy + 8)));
        u0 = _mm256_sub_ps(_mm256_load_ps(dst + 64), _mm256_loadu_ps(yt + 2 * ldy + 0));
        u1 = _mm256_sub_ps(_mm256_load_ps(dst + 72), _mm256_loadu_ps(yt + 2 * ldy + 8));
        v0 = _mm256_sub_ps(_mm256_load_ps(dst + 80), _mm256_loadu_ps(yt + 3 * ldy + 0));
        v1 = _mm256_sub_ps(_mm256_load_ps(dst + 88), _mm256_loadu_ps(yt + 3 * ldy + 8));
        _mm256_store_ps(dst + 64, u0); _mm256_store_ps(dst + 72, u1);
        _mm256_store_ps(dst + 80, v0); _mm256_store_ps(dst + 88, v1);
        e0 = _mm256_fmadd_ps(u0, v0, e0); e1 = _mm256_fmadd_ps(u1, v1, e1);
        _mm256_store_ps(dst +  96, _mm256_sub_ps(_mm256_load_ps(dst +  96), _mm256_loadu_ps(ys + 2 * ldy + 0)));
        _mm256_store_ps(dst + 104, _mm256_sub_ps(_mm256_load_ps(dst + 104), _mm256_loadu_ps(ys + 2 * ldy + 8)));
        _mm256_store_ps(dst + 112, _mm256_sub_ps(_mm256_load_ps(dst + 112), _mm256_loadu_ps(ys + 3 * ldy + 0)));
        _mm256_store_ps(dst + 120, _mm256_sub_ps(_mm256_load_ps(dst + 120), _mm256_loadu_ps(ys + 3 * ldy + 8)));
        _mm256_store_ps(neg_eta + jb * 16 + 0, _mm256_sub_ps(z, e0));
        _mm256_store_ps(neg_eta + jb * 16 + 8, _mm256_sub_ps(z, e1));
    }
}

static inline void mat_add_256(const float * restrict X, int ldx, const float * restrict Y, int ldy, float * restrict Z, int ldz) {
    for (int i = 0; i < 256; ++i) {
        const float *x = X + (size_t)i * ldx, *y = Y + (size_t)i * ldy;
        float *z = Z + (size_t)i * ldz;
        for (int j = 0; j < 256; j += 16) {
            _mm256_storeu_ps(z + j,     _mm256_add_ps(_mm256_loadu_ps(x + j),     _mm256_loadu_ps(y + j)));
            _mm256_storeu_ps(z + j + 8, _mm256_add_ps(_mm256_loadu_ps(x + j + 8), _mm256_loadu_ps(y + j + 8)));
        }
    }
}

static inline void mat_sub_256(const float * restrict X, int ldx, const float * restrict Y, int ldy, float * restrict Z, int ldz) {
    for (int i = 0; i < 256; ++i) {
        const float *x = X + (size_t)i * ldx, *y = Y + (size_t)i * ldy;
        float *z = Z + (size_t)i * ldz;
        for (int j = 0; j < 256; j += 16) {
            _mm256_storeu_ps(z + j,     _mm256_sub_ps(_mm256_loadu_ps(x + j),     _mm256_loadu_ps(y + j)));
            _mm256_storeu_ps(z + j + 8, _mm256_sub_ps(_mm256_loadu_ps(x + j + 8), _mm256_loadu_ps(y + j + 8)));
        }
    }
}

static inline void xi_view4(const float *A128,int lda, float * restrict out) {
    __m256 a0 = _mm256_loadu_ps(A128 + 0*lda), a1 = _mm256_loadu_ps(A128 + 1*lda);
    __m256 a2 = _mm256_loadu_ps(A128 + 2*lda), a3 = _mm256_loadu_ps(A128 + 3*lda);
    __m256 p01 = _mm256_mul_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD));
    __m256 p23 = _mm256_mul_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD));
    for (int k = 8; k < 80; k += 8) {
        a0 = _mm256_loadu_ps(A128 + 0*lda + k); a1 = _mm256_loadu_ps(A128 + 1*lda + k);
        a2 = _mm256_loadu_ps(A128 + 2*lda + k); a3 = _mm256_loadu_ps(A128 + 3*lda + k);
        p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD), p01);
        p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD), p23);
    }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));
    __m128 t0 = _mm_loadu_ps(A128 + 0*lda + 80), t1 = _mm_loadu_ps(A128 + 1*lda + 80);
    __m128 t2 = _mm_loadu_ps(A128 + 2*lda + 80), t3 = _mm_loadu_ps(A128 + 3*lda + 80);
    s01 = _mm_fmadd_ps(_mm_shuffle_ps(t0, t1, 0x88), _mm_shuffle_ps(t0, t1, 0xDD), s01);
    s23 = _mm_fmadd_ps(_mm_shuffle_ps(t2, t3, 0x88), _mm_shuffle_ps(t2, t3, 0xDD), s23);
    _mm_store_ps(out, _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD)));
}


static inline void xi_view_128(const float *a,int lda,float *xi){
    for(int i=0;i<128;i+=4) xi_view4(a+i*lda,lda,xi+i);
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

#define MIX128_CORE_v256 \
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
    "movq $10, %[gcnt]\n\t" \
    ".p2align 5\n\t" \
    "1:\n\t" \
    STD128_K_v256( 0, -128) TRK128_PAIR_v256( 0,  -64) \
    STD128_K_v256( 4,   64) TRK128_PAIR_v256( 8,  128) \
    STD128_K_v256( 8,  256) TRK128_PAIR_v256(16,  320) \
    STD128_K_v256(12,  448) TRK128_PAIR_v256(24,  512) \
    "addq $32,  %[at]\n\t" \
    "addq $16,  %[as]\n\t" \
    "addq $768, %[bp]\n\t" \
    "decq %[gcnt]\n\t" \
    "jnz 1b\n\t" \
    STD128_K_v256( 0, -128) \
    TRK128_PAIR_v256(0, -64) \
    STD128_K_v256( 4,   64) \
    TRK128_PAIR_v256(8, 128) \
    STD128_K_v256( 8,  256) \
    STD128_K_v256(12,  320)

static __attribute__((noinline)) void run_bp_128_store_v256(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *at = A128, *as = A128 + 84;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v256
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $3776, %[at]\n\t" "addq $3936, %[as]\n\t" "subq $7680, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [cp] "+r"(cp), [xp] "+r"(xp), [icnt] "+r"(icnt), [gcnt] "+r"(gcnt)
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
    for (int jb = 0; jb < 8; ++jb) {
        const float *at = A128, *as = A128 + 84;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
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
            "addq $3776, %[at]\n\t" "addq $3936, %[as]\n\t" "subq $7680, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [cp] "+r"(cp), [xp] "+r"(xp), [icnt] "+r"(icnt), [gcnt] "+r"(gcnt)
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
    for (int jb = 0; jb < 8; ++jb) {
        const float *at = A128, *as = A128 + 84;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        const float *xsrc = X128 + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v256
            "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps  512(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  544(%[x]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 1024(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 1056(%[x]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 1536(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 1568(%[x]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $2048, %[x]\n\t"
            "addq $3776, %[at]\n\t" "addq $3936, %[as]\n\t" "subq $7680, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [cp] "+r"(cp), [xp] "+r"(xp), [x] "+r"(xsrc), [icnt] "+r"(icnt), [gcnt] "+r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
#define STD128_K_v512(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vbroadcastss " #oa "(%[as]),      %%ymm12\n\t" \
    "vbroadcastss " #oa "+2048(%[as]),  %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss " #oa "+4096(%[as]), %%ymm14\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss " #oa "+6144(%[as]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"

#define TRK128_ROW_v512(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[at]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+4(%[at]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define TRK128_PAIR_v512(oa, ob) \
    "vmovaps " #ob "(%[bp]),    %%ymm8\n\t" \
    "vmovaps " #ob "+32(%[bp]), %%ymm9\n\t" \
    "vmovaps " #ob "+64(%[bp]), %%ymm10\n\t" \
    "vmovaps " #ob "+96(%[bp]), %%ymm11\n\t" \
    TRK128_ROW_v512(   0, oa, "ymm0", "ymm1") \
    TRK128_ROW_v512( 2048, oa, "ymm2", "ymm3") \
    TRK128_ROW_v512(4096, oa, "ymm4", "ymm5") \
    TRK128_ROW_v512(6144, oa, "ymm6", "ymm7")

#define MIX128_CORE_v512 \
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
    "movq $10, %[gcnt]\n\t" \
    ".p2align 5\n\t" \
    "1:\n\t" \
    STD128_K_v512( 0, -128) TRK128_PAIR_v512( 0,  -64) \
    STD128_K_v512( 4,   64) TRK128_PAIR_v512( 8,  128) \
    STD128_K_v512( 8,  256) TRK128_PAIR_v512(16,  320) \
    STD128_K_v512(12,  448) TRK128_PAIR_v512(24,  512) \
    "addq $32,  %[at]\n\t" \
    "addq $16,  %[as]\n\t" \
    "addq $768, %[bp]\n\t" \
    "decq %[gcnt]\n\t" \
    "jnz 1b\n\t" \
    STD128_K_v512( 0, -128) \
    TRK128_PAIR_v512(0, -64) \
    STD128_K_v512( 4,   64) \
    TRK128_PAIR_v512(8, 128) \
    STD128_K_v512( 8,  256) \
    STD128_K_v512(12,  320)

static __attribute__((noinline)) void run_bp_128_store_v512(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *at = A128, *as = A128 + 84;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v512
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $7872, %[at]\n\t" "addq $8032, %[as]\n\t" "subq $7680, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [cp] "+r"(cp), [xp] "+r"(xp), [icnt] "+r"(icnt), [gcnt] "+r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void run_bp_128_sub_v512(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *at = A128, *as = A128 + 84;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v512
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
            "addq $7872, %[at]\n\t" "addq $8032, %[as]\n\t" "subq $7680, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [cp] "+r"(cp), [xp] "+r"(xp), [icnt] "+r"(icnt), [gcnt] "+r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
    }
}
static __attribute__((noinline)) void run_bp_128_addx_v512(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta, const float * restrict X128)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *at = A128, *as = A128 + 84;
        const float *bp = Bp + jb * BP_STRIDE + 32;
        const float *xp = xi, *ne = neg_eta + jb * 16;
        float *cp = C + jb * 16;
        const float *xsrc = X128 + jb * 16;
        ptrdiff_t icnt = 32, gcnt = 0;
        __asm__ __volatile__ (
            ".p2align 5\n\t" "2:\n\t"
            MIX128_CORE_v512
            "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
            "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps  512(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  544(%[x]), %%ymm3, %%ymm3\n\t"
            "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 1024(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 1056(%[x]), %%ymm5, %%ymm5\n\t"
            "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "vaddps 1536(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 1568(%[x]), %%ymm7, %%ymm7\n\t"
            "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
            "addq $2048, %[x]\n\t"
            "addq $7872, %[at]\n\t" "addq $8032, %[as]\n\t" "subq $7680, %[bp]\n\t" "addq $16, %[xp]\n\t"
            "decq %[icnt]\n\t" "jnz 2b\n\t"
            : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [cp] "+r"(cp), [xp] "+r"(xp), [x] "+r"(xsrc), [icnt] "+r"(icnt), [gcnt] "+r"(gcnt)
            : [ldc] "r"(ldc_b), [ne] "r"(ne)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
        );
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

    xi_view_128(A11, lda, ws.xi);
    pack_B_128_eta(B11, ldb, ws.Bp128, ws.neg_eta);
    if(lda==256) run_bp_128_store_v256(A11, ws.Bp128, ws.Xb1, 128, ws.xi, ws.neg_eta); else run_bp_128_store_v512(A11, ws.Bp128, ws.Xb1, 128, ws.xi, ws.neg_eta);

    for (int i = 0; i < 128; ++i) {
        const float *x = ws.Xb1 + (size_t)i * 128;
        float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
        float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
        for (int j = 0; j < 128; j += 16) {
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

    xi_view_128(A22, lda, ws.xi);
    sub_packed_minus_row_128_eta(ws.Yb1, B21, ldb, ws.neg_eta);
    if(lda==256) run_bp_128_sub_v256(A22, ws.Yb1, C21, ldc, ws.xi, ws.neg_eta); else run_bp_128_sub_v512(A22, ws.Yb1, C21, ldc, ws.xi, ws.neg_eta);

    xi_view_128(A12, lda, ws.xi);
    pack_B_128_eta(B21, ldb, ws.Bp128, ws.neg_eta);
    if(lda==256) run_bp_128_addx_v256(A12, ws.Bp128, C11, ldc, ws.xi, ws.neg_eta, ws.Xb1); else run_bp_128_addx_v512(A12, ws.Bp128, C11, ldc, ws.xi, ws.neg_eta, ws.Xb1);
}

static void strassen_512(const float * restrict A, const float * restrict B, float * restrict C) {
    const int lda = 512, ldb = 512, ldc = 512;
    const float *A11 = A, *A12 = A + 256, *A21 = A + 256 * 512, *A22 = A21 + 256;
    const float *B11 = B, *B12 = B + 256, *B21 = B + 256 * 512, *B22 = B21 + 256;
    float *C11 = C, *C12 = C + 256, *C21 = C + 256 * 512, *C22 = C21 + 256;

    mat_sub_256(A11, lda, A21, lda, ws.Xb0, 256);
    mat_sub_256(B22, ldb, B12, ldb, ws.Yb0, 256);
    strassen_256(ws.Xb0, 256, ws.Yb0, 256, C21, ldc);

    mat_add_256(A21, lda, A22, lda, ws.Xb0, 256);
    mat_sub_256(B12, ldb, B11, ldb, ws.Yb0, 256);
    strassen_256(ws.Xb0, 256, ws.Yb0, 256, C22, ldc);

    mat_sub_256(ws.Xb0, 256, A11, lda, ws.Xb0, 256);
    mat_sub_256(B22, ldb, ws.Yb0, 256, ws.Yb0, 256);
    strassen_256(ws.Xb0, 256, ws.Yb0, 256, C12, ldc);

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
