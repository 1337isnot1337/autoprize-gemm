/* Extends rpinho #451, https://autoprize.org/api/submission?id=451.
   Use 40 Winograd pairs between contiguous 40-row blocks, and interleave the remaining
   48 ordinary products into the packed depth sequence consumed by each leaf. */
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
    "vbroadcastss " #ro "+" #oa "+160(%[at]), %%ymm13\n\t" \
    "vaddps %%ymm10, %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm8,  %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm9,  %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define BOTH128(sa, so, pa, po) \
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
    TRK128_ROW(   0, pa, "ymm0", "ymm1") \
    TRK128_ROW( 512, pa, "ymm2", "ymm3") \
    TRK128_ROW(1024, pa, "ymm4", "ymm5") \
    TRK128_ROW(1536, pa, "ymm6", "ymm7")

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
    "movq $8, %[gcnt]\n\t" \
    ".p2align 5\n\t" \
    "1:\n\t" \
 BOTH128(0,-128,0,-64) \
    BOTH128(4,64,4,128) \
    BOTH128(8,256,8,320) \
    BOTH128(12,448,12,512) \
    STD128_K(16,640) \
    BOTH128(20,704,16,768) \
    "addq $20, %[at]\n\t" \
    "addq $24, %[as]\n\t" \
    "addq $1024, %[bp]\n\t" \
    "decq %[gcnt]\n\t" \
    "jnz 1b\n\t"

static __attribute__((noinline)) void run_bp_128_store(
    const float * restrict A128, const float * restrict Bp, float * restrict C, int ldc,
    const float * restrict xi, const float * restrict neg_eta)
{
    long ldc_b = (long)ldc * 4;
    for (int jb = 0; jb < 8; ++jb) {
        const float *at = A128, *as = A128 + 80;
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
            "addq $1888, %[at]\n\t" "addq $1856, %[as]\n\t" "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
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
        const float *at = A128, *as = A128 + 80;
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
            "addq $1888, %[at]\n\t" "addq $1856, %[as]\n\t" "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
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
        const float *at = A128, *as = A128 + 80;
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
            "addq $1888, %[at]\n\t" "addq $1856, %[as]\n\t" "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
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
#undef BOTH128
#undef MIX128_CORE


static __attribute__((noinline)) void copy_A_128_xi(const float *x,int lx,float *dst,float *xi){
    for(int i=0;i<128;i+=4){
        __m256 sum[4]={0};
        for(int k=0;k<40;k+=8)for(int r=0;r<4;++r){
            __m256 u=_mm256_loadu_ps(x+(i+r)*lx+k),v=_mm256_loadu_ps(x+(i+r)*lx+40+k);
            _mm256_store_ps(dst+(i+r)*128+k,u); _mm256_store_ps(dst+(i+r)*128+40+k,v);
            sum[r]=_mm256_fmadd_ps(u,v,sum[r]);
        }
        __m256 lo=_mm256_hadd_ps(sum[0],sum[1]),hi=_mm256_hadd_ps(sum[2],sum[3]);
        __m256 v=_mm256_hadd_ps(lo,hi);
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1)));
        for(int r=0;r<4;++r) for(int k=80;k<128;k+=8)_mm256_store_ps(dst+(i+r)*128+k,_mm256_loadu_ps(x+(i+r)*lx+k));
    }
}

static __attribute__((noinline)) void mat_sub_128_xi(const float *x,int lx,const float *y,int ly,float *dst,float *xi){
    for(int i=0;i<128;i+=4){
        __m256 sum[4]={0};
        for(int k=0;k<40;k+=8)for(int r=0;r<4;++r){
            __m256 u=_mm256_sub_ps(_mm256_loadu_ps(x+(i+r)*lx+k),_mm256_loadu_ps(y+(i+r)*ly+k)),v=_mm256_sub_ps(_mm256_loadu_ps(x+(i+r)*lx+40+k),_mm256_loadu_ps(y+(i+r)*ly+40+k));
            _mm256_store_ps(dst+(i+r)*128+k,u); _mm256_store_ps(dst+(i+r)*128+40+k,v);
            sum[r]=_mm256_fmadd_ps(u,v,sum[r]);
        }
        __m256 lo=_mm256_hadd_ps(sum[0],sum[1]),hi=_mm256_hadd_ps(sum[2],sum[3]);
        __m256 v=_mm256_hadd_ps(lo,hi);
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1)));
        for(int r=0;r<4;++r) for(int k=80;k<128;k+=8)_mm256_store_ps(dst+(i+r)*128+k,_mm256_sub_ps(_mm256_loadu_ps(x+(i+r)*lx+k),_mm256_loadu_ps(y+(i+r)*ly+k)));
    }
}

static __attribute__((noinline)) void mat_add_128_xi(const float *x,int lx,const float *y,int ly,float *dst,float *xi){
    for(int i=0;i<128;i+=4){
        __m256 sum[4]={0};
        for(int k=0;k<40;k+=8)for(int r=0;r<4;++r){
            __m256 u=_mm256_add_ps(_mm256_loadu_ps(x+(i+r)*lx+k),_mm256_loadu_ps(y+(i+r)*ly+k)),v=_mm256_add_ps(_mm256_loadu_ps(x+(i+r)*lx+40+k),_mm256_loadu_ps(y+(i+r)*ly+40+k));
            _mm256_store_ps(dst+(i+r)*128+k,u); _mm256_store_ps(dst+(i+r)*128+40+k,v);
            sum[r]=_mm256_fmadd_ps(u,v,sum[r]);
        }
        __m256 lo=_mm256_hadd_ps(sum[0],sum[1]),hi=_mm256_hadd_ps(sum[2],sum[3]);
        __m256 v=_mm256_hadd_ps(lo,hi);
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1)));
        for(int r=0;r<4;++r) for(int k=80;k<128;k+=8)_mm256_store_ps(dst+(i+r)*128+k,_mm256_add_ps(_mm256_loadu_ps(x+(i+r)*lx+k),_mm256_loadu_ps(y+(i+r)*ly+k)));
    }
}
static __attribute__((noinline)) void pack_B_128_eta(const float *x,int lx,float *out,float *eta){
    for(int j=0;j<128;j+=16) for(int lane=0;lane<16;lane+=8){
        float *dst=out+(j/16)*BP_STRIDE+lane; __m256 e=_mm256_setzero_ps();
        for(int g=0;g<8;++g,dst+=256){
            __m256 s0=_mm256_loadu_ps(x+(80+g*6+0)*lx+j+lane); _mm256_store_ps(dst+0,s0);
            __m256 u0=_mm256_loadu_ps(x+(g*5+0)*lx+j+lane); _mm256_store_ps(dst+16,u0);
            __m256 v0=_mm256_loadu_ps(x+(40+g*5+0)*lx+j+lane); _mm256_store_ps(dst+32,v0);
            e=_mm256_fnmadd_ps(u0,v0,e);
            __m256 s1=_mm256_loadu_ps(x+(80+g*6+1)*lx+j+lane); _mm256_store_ps(dst+48,s1);
            __m256 u1=_mm256_loadu_ps(x+(g*5+1)*lx+j+lane); _mm256_store_ps(dst+64,u1);
            __m256 v1=_mm256_loadu_ps(x+(40+g*5+1)*lx+j+lane); _mm256_store_ps(dst+80,v1);
            e=_mm256_fnmadd_ps(u1,v1,e);
            __m256 s2=_mm256_loadu_ps(x+(80+g*6+2)*lx+j+lane); _mm256_store_ps(dst+96,s2);
            __m256 u2=_mm256_loadu_ps(x+(g*5+2)*lx+j+lane); _mm256_store_ps(dst+112,u2);
            __m256 v2=_mm256_loadu_ps(x+(40+g*5+2)*lx+j+lane); _mm256_store_ps(dst+128,v2);
            e=_mm256_fnmadd_ps(u2,v2,e);
            __m256 s3=_mm256_loadu_ps(x+(80+g*6+3)*lx+j+lane); _mm256_store_ps(dst+144,s3);
            __m256 u3=_mm256_loadu_ps(x+(g*5+3)*lx+j+lane); _mm256_store_ps(dst+160,u3);
            __m256 v3=_mm256_loadu_ps(x+(40+g*5+3)*lx+j+lane); _mm256_store_ps(dst+176,v3);
            e=_mm256_fnmadd_ps(u3,v3,e);
            __m256 s4=_mm256_loadu_ps(x+(80+g*6+4)*lx+j+lane); _mm256_store_ps(dst+192,s4);
            __m256 s5=_mm256_loadu_ps(x+(80+g*6+5)*lx+j+lane); _mm256_store_ps(dst+208,s5);
            __m256 u4=_mm256_loadu_ps(x+(g*5+4)*lx+j+lane); _mm256_store_ps(dst+224,u4);
            __m256 v4=_mm256_loadu_ps(x+(40+g*5+4)*lx+j+lane); _mm256_store_ps(dst+240,v4);
            e=_mm256_fnmadd_ps(u4,v4,e);
        }
        _mm256_store_ps(eta+j+lane,e);
    }
}
static __attribute__((noinline)) void sub_packB_128_eta(const float *x,int lx,const float *y,int ly,float *out,float *eta){
    for(int j=0;j<128;j+=16) for(int lane=0;lane<16;lane+=8){
        float *dst=out+(j/16)*BP_STRIDE+lane; __m256 e=_mm256_setzero_ps();
        for(int g=0;g<8;++g,dst+=256){
            __m256 s0=_mm256_sub_ps(_mm256_loadu_ps(x+(80+g*6+0)*lx+j+lane),_mm256_loadu_ps(y+(80+g*6+0)*ly+j+lane)); _mm256_store_ps(dst+0,s0);
            __m256 u0=_mm256_sub_ps(_mm256_loadu_ps(x+(g*5+0)*lx+j+lane),_mm256_loadu_ps(y+(g*5+0)*ly+j+lane)); _mm256_store_ps(dst+16,u0);
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(x+(40+g*5+0)*lx+j+lane),_mm256_loadu_ps(y+(40+g*5+0)*ly+j+lane)); _mm256_store_ps(dst+32,v0);
            e=_mm256_fnmadd_ps(u0,v0,e);
            __m256 s1=_mm256_sub_ps(_mm256_loadu_ps(x+(80+g*6+1)*lx+j+lane),_mm256_loadu_ps(y+(80+g*6+1)*ly+j+lane)); _mm256_store_ps(dst+48,s1);
            __m256 u1=_mm256_sub_ps(_mm256_loadu_ps(x+(g*5+1)*lx+j+lane),_mm256_loadu_ps(y+(g*5+1)*ly+j+lane)); _mm256_store_ps(dst+64,u1);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(x+(40+g*5+1)*lx+j+lane),_mm256_loadu_ps(y+(40+g*5+1)*ly+j+lane)); _mm256_store_ps(dst+80,v1);
            e=_mm256_fnmadd_ps(u1,v1,e);
            __m256 s2=_mm256_sub_ps(_mm256_loadu_ps(x+(80+g*6+2)*lx+j+lane),_mm256_loadu_ps(y+(80+g*6+2)*ly+j+lane)); _mm256_store_ps(dst+96,s2);
            __m256 u2=_mm256_sub_ps(_mm256_loadu_ps(x+(g*5+2)*lx+j+lane),_mm256_loadu_ps(y+(g*5+2)*ly+j+lane)); _mm256_store_ps(dst+112,u2);
            __m256 v2=_mm256_sub_ps(_mm256_loadu_ps(x+(40+g*5+2)*lx+j+lane),_mm256_loadu_ps(y+(40+g*5+2)*ly+j+lane)); _mm256_store_ps(dst+128,v2);
            e=_mm256_fnmadd_ps(u2,v2,e);
            __m256 s3=_mm256_sub_ps(_mm256_loadu_ps(x+(80+g*6+3)*lx+j+lane),_mm256_loadu_ps(y+(80+g*6+3)*ly+j+lane)); _mm256_store_ps(dst+144,s3);
            __m256 u3=_mm256_sub_ps(_mm256_loadu_ps(x+(g*5+3)*lx+j+lane),_mm256_loadu_ps(y+(g*5+3)*ly+j+lane)); _mm256_store_ps(dst+160,u3);
            __m256 v3=_mm256_sub_ps(_mm256_loadu_ps(x+(40+g*5+3)*lx+j+lane),_mm256_loadu_ps(y+(40+g*5+3)*ly+j+lane)); _mm256_store_ps(dst+176,v3);
            e=_mm256_fnmadd_ps(u3,v3,e);
            __m256 s4=_mm256_sub_ps(_mm256_loadu_ps(x+(80+g*6+4)*lx+j+lane),_mm256_loadu_ps(y+(80+g*6+4)*ly+j+lane)); _mm256_store_ps(dst+192,s4);
            __m256 s5=_mm256_sub_ps(_mm256_loadu_ps(x+(80+g*6+5)*lx+j+lane),_mm256_loadu_ps(y+(80+g*6+5)*ly+j+lane)); _mm256_store_ps(dst+208,s5);
            __m256 u4=_mm256_sub_ps(_mm256_loadu_ps(x+(g*5+4)*lx+j+lane),_mm256_loadu_ps(y+(g*5+4)*ly+j+lane)); _mm256_store_ps(dst+224,u4);
            __m256 v4=_mm256_sub_ps(_mm256_loadu_ps(x+(40+g*5+4)*lx+j+lane),_mm256_loadu_ps(y+(40+g*5+4)*ly+j+lane)); _mm256_store_ps(dst+240,v4);
            e=_mm256_fnmadd_ps(u4,v4,e);
        }
        _mm256_store_ps(eta+j+lane,e);
    }
}
static __attribute__((noinline)) void sub_row_minus_packed_128_eta(const float *x,int lx,float *out,float *eta){
    for(int j=0;j<128;j+=16) for(int lane=0;lane<16;lane+=8){
        float *dst=out+(j/16)*BP_STRIDE+lane; __m256 e=_mm256_setzero_ps();
        for(int g=0;g<8;++g,dst+=256){
            __m256 s0=_mm256_sub_ps(_mm256_loadu_ps(x+(80+g*6+0)*lx+j+lane),_mm256_load_ps(dst+0)); _mm256_store_ps(dst+0,s0);
            __m256 u0=_mm256_sub_ps(_mm256_loadu_ps(x+(g*5+0)*lx+j+lane),_mm256_load_ps(dst+16)); _mm256_store_ps(dst+16,u0);
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(x+(40+g*5+0)*lx+j+lane),_mm256_load_ps(dst+32)); _mm256_store_ps(dst+32,v0);
            e=_mm256_fnmadd_ps(u0,v0,e);
            __m256 s1=_mm256_sub_ps(_mm256_loadu_ps(x+(80+g*6+1)*lx+j+lane),_mm256_load_ps(dst+48)); _mm256_store_ps(dst+48,s1);
            __m256 u1=_mm256_sub_ps(_mm256_loadu_ps(x+(g*5+1)*lx+j+lane),_mm256_load_ps(dst+64)); _mm256_store_ps(dst+64,u1);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(x+(40+g*5+1)*lx+j+lane),_mm256_load_ps(dst+80)); _mm256_store_ps(dst+80,v1);
            e=_mm256_fnmadd_ps(u1,v1,e);
            __m256 s2=_mm256_sub_ps(_mm256_loadu_ps(x+(80+g*6+2)*lx+j+lane),_mm256_load_ps(dst+96)); _mm256_store_ps(dst+96,s2);
            __m256 u2=_mm256_sub_ps(_mm256_loadu_ps(x+(g*5+2)*lx+j+lane),_mm256_load_ps(dst+112)); _mm256_store_ps(dst+112,u2);
            __m256 v2=_mm256_sub_ps(_mm256_loadu_ps(x+(40+g*5+2)*lx+j+lane),_mm256_load_ps(dst+128)); _mm256_store_ps(dst+128,v2);
            e=_mm256_fnmadd_ps(u2,v2,e);
            __m256 s3=_mm256_sub_ps(_mm256_loadu_ps(x+(80+g*6+3)*lx+j+lane),_mm256_load_ps(dst+144)); _mm256_store_ps(dst+144,s3);
            __m256 u3=_mm256_sub_ps(_mm256_loadu_ps(x+(g*5+3)*lx+j+lane),_mm256_load_ps(dst+160)); _mm256_store_ps(dst+160,u3);
            __m256 v3=_mm256_sub_ps(_mm256_loadu_ps(x+(40+g*5+3)*lx+j+lane),_mm256_load_ps(dst+176)); _mm256_store_ps(dst+176,v3);
            e=_mm256_fnmadd_ps(u3,v3,e);
            __m256 s4=_mm256_sub_ps(_mm256_loadu_ps(x+(80+g*6+4)*lx+j+lane),_mm256_load_ps(dst+192)); _mm256_store_ps(dst+192,s4);
            __m256 s5=_mm256_sub_ps(_mm256_loadu_ps(x+(80+g*6+5)*lx+j+lane),_mm256_load_ps(dst+208)); _mm256_store_ps(dst+208,s5);
            __m256 u4=_mm256_sub_ps(_mm256_loadu_ps(x+(g*5+4)*lx+j+lane),_mm256_load_ps(dst+224)); _mm256_store_ps(dst+224,u4);
            __m256 v4=_mm256_sub_ps(_mm256_loadu_ps(x+(40+g*5+4)*lx+j+lane),_mm256_load_ps(dst+240)); _mm256_store_ps(dst+240,v4);
            e=_mm256_fnmadd_ps(u4,v4,e);
        }
        _mm256_store_ps(eta+j+lane,e);
    }
}
static __attribute__((noinline)) void sub_packed_minus_row_128_eta(float *out,const float *y,int ly,float *eta){
    for(int j=0;j<128;j+=16) for(int lane=0;lane<16;lane+=8){
        float *dst=out+(j/16)*BP_STRIDE+lane; __m256 e=_mm256_setzero_ps();
        for(int g=0;g<8;++g,dst+=256){
            __m256 s0=_mm256_sub_ps(_mm256_load_ps(dst+0),_mm256_loadu_ps(y+(80+g*6+0)*ly+j+lane)); _mm256_store_ps(dst+0,s0);
            __m256 u0=_mm256_sub_ps(_mm256_load_ps(dst+16),_mm256_loadu_ps(y+(g*5+0)*ly+j+lane)); _mm256_store_ps(dst+16,u0);
            __m256 v0=_mm256_sub_ps(_mm256_load_ps(dst+32),_mm256_loadu_ps(y+(40+g*5+0)*ly+j+lane)); _mm256_store_ps(dst+32,v0);
            e=_mm256_fnmadd_ps(u0,v0,e);
            __m256 s1=_mm256_sub_ps(_mm256_load_ps(dst+48),_mm256_loadu_ps(y+(80+g*6+1)*ly+j+lane)); _mm256_store_ps(dst+48,s1);
            __m256 u1=_mm256_sub_ps(_mm256_load_ps(dst+64),_mm256_loadu_ps(y+(g*5+1)*ly+j+lane)); _mm256_store_ps(dst+64,u1);
            __m256 v1=_mm256_sub_ps(_mm256_load_ps(dst+80),_mm256_loadu_ps(y+(40+g*5+1)*ly+j+lane)); _mm256_store_ps(dst+80,v1);
            e=_mm256_fnmadd_ps(u1,v1,e);
            __m256 s2=_mm256_sub_ps(_mm256_load_ps(dst+96),_mm256_loadu_ps(y+(80+g*6+2)*ly+j+lane)); _mm256_store_ps(dst+96,s2);
            __m256 u2=_mm256_sub_ps(_mm256_load_ps(dst+112),_mm256_loadu_ps(y+(g*5+2)*ly+j+lane)); _mm256_store_ps(dst+112,u2);
            __m256 v2=_mm256_sub_ps(_mm256_load_ps(dst+128),_mm256_loadu_ps(y+(40+g*5+2)*ly+j+lane)); _mm256_store_ps(dst+128,v2);
            e=_mm256_fnmadd_ps(u2,v2,e);
            __m256 s3=_mm256_sub_ps(_mm256_load_ps(dst+144),_mm256_loadu_ps(y+(80+g*6+3)*ly+j+lane)); _mm256_store_ps(dst+144,s3);
            __m256 u3=_mm256_sub_ps(_mm256_load_ps(dst+160),_mm256_loadu_ps(y+(g*5+3)*ly+j+lane)); _mm256_store_ps(dst+160,u3);
            __m256 v3=_mm256_sub_ps(_mm256_load_ps(dst+176),_mm256_loadu_ps(y+(40+g*5+3)*ly+j+lane)); _mm256_store_ps(dst+176,v3);
            e=_mm256_fnmadd_ps(u3,v3,e);
            __m256 s4=_mm256_sub_ps(_mm256_load_ps(dst+192),_mm256_loadu_ps(y+(80+g*6+4)*ly+j+lane)); _mm256_store_ps(dst+192,s4);
            __m256 s5=_mm256_sub_ps(_mm256_load_ps(dst+208),_mm256_loadu_ps(y+(80+g*6+5)*ly+j+lane)); _mm256_store_ps(dst+208,s5);
            __m256 u4=_mm256_sub_ps(_mm256_load_ps(dst+224),_mm256_loadu_ps(y+(g*5+4)*ly+j+lane)); _mm256_store_ps(dst+224,u4);
            __m256 v4=_mm256_sub_ps(_mm256_load_ps(dst+240),_mm256_loadu_ps(y+(40+g*5+4)*ly+j+lane)); _mm256_store_ps(dst+240,v4);
            e=_mm256_fnmadd_ps(u4,v4,e);
        }
        _mm256_store_ps(eta+j+lane,e);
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
    run_bp_128_store(ws.Acopy, ws.Bp128, ws.Xb1, 128, ws.xi, ws.neg_eta);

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

    for (int i = 0; i < 256; ++i) {
        const float *a11 = A11 + i * 512, *a21 = A21 + i * 512;
        const float *b22 = B22 + i * 512, *b12 = B12 + i * 512;
        float *xb = ws.Xb0 + i * 256, *yb = ws.Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_sub_ps(_mm256_loadu_ps(a11 + j),     _mm256_loadu_ps(a21 + j)));
            _mm256_store_ps(xb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(a11 + j + 8), _mm256_loadu_ps(a21 + j + 8)));
            _mm256_store_ps(yb + j,     _mm256_sub_ps(_mm256_loadu_ps(b22 + j),     _mm256_loadu_ps(b12 + j)));
            _mm256_store_ps(yb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(b22 + j + 8), _mm256_loadu_ps(b12 + j + 8)));
        }
    }
    strassen_256(ws.Xb0, 256, ws.Yb0, 256, C21, ldc);

    for (int i = 0; i < 256; ++i) {
        const float *a21 = A21 + i * 512, *a22 = A22 + i * 512;
        const float *b12 = B12 + i * 512, *b11 = B11 + i * 512;
        float *xb = ws.Xb0 + i * 256, *yb = ws.Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_add_ps(_mm256_loadu_ps(a21 + j),     _mm256_loadu_ps(a22 + j)));
            _mm256_store_ps(xb + j + 8, _mm256_add_ps(_mm256_loadu_ps(a21 + j + 8), _mm256_loadu_ps(a22 + j + 8)));
            _mm256_store_ps(yb + j,     _mm256_sub_ps(_mm256_loadu_ps(b12 + j),     _mm256_loadu_ps(b11 + j)));
            _mm256_store_ps(yb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(b12 + j + 8), _mm256_loadu_ps(b11 + j + 8)));
        }
    }
    strassen_256(ws.Xb0, 256, ws.Yb0, 256, C22, ldc);

    for (int i = 0; i < 256; ++i) {
        const float *a11 = A11 + i * 512, *b22 = B22 + i * 512;
        float *xb = ws.Xb0 + i * 256, *yb = ws.Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_sub_ps(_mm256_load_ps(xb + j),     _mm256_loadu_ps(a11 + j)));
            _mm256_store_ps(xb + j + 8, _mm256_sub_ps(_mm256_load_ps(xb + j + 8), _mm256_loadu_ps(a11 + j + 8)));
            _mm256_store_ps(yb + j,     _mm256_sub_ps(_mm256_loadu_ps(b22 + j),     _mm256_load_ps(yb + j)));
            _mm256_store_ps(yb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(b22 + j + 8), _mm256_load_ps(yb + j + 8)));
        }
    }
    strassen_256(ws.Xb0, 256, ws.Yb0, 256, C12, ldc);

    for (int i = 0; i < 256; ++i) {
        const float *a12 = A12 + i * 512;
        float *xb = ws.Xb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_sub_ps(_mm256_loadu_ps(a12 + j),     _mm256_load_ps(xb + j)));
            _mm256_store_ps(xb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(a12 + j + 8), _mm256_load_ps(xb + j + 8)));
        }
    }
    strassen_256(ws.Xb0, 256, B22, ldb, C11, ldc);

    strassen_256(A11, lda, B11, ldb, ws.Xb0, 256);

    for (int i = 0; i < 256; ++i) {
        const float *x = ws.Xb0 + (size_t)i * 256;
        const float *bs = B21 + (size_t)i * 512;
        float *t4 = ws.Yb0 + (size_t)i * 256;
        float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
        float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(t4 + j,     _mm256_sub_ps(_mm256_load_ps(t4 + j),     _mm256_loadu_ps(bs + j)));
            _mm256_store_ps(t4 + j + 8, _mm256_sub_ps(_mm256_load_ps(t4 + j + 8), _mm256_loadu_ps(bs + j + 8)));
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
