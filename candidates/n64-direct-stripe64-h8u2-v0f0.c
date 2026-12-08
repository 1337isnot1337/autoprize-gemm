/* Davis, derived from tcb_dna #456 (https://autoprize.org/api/submission?id=456).
   Four-row depth-striped direct product, panel packing and initial Winograd corrections. */
#include <stddef.h>
#include <stdint.h>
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
/*
 * N=256 Batch 4 (1-level Strassen 256 -> 7 x 128) + 1-pointer in-order SSP leaf!
 *  - Exact 24-load = 24-FMA balance per 4 k-steps (ZERO tail, 100% disp8 Bp, 1 A pointer = 4 streams!)
 *  - Zero-stall swapped S0->S1->P_odd advance-loading + asmi (icnt=32)
 *  - 1-FMA/4-rows shuffle xi fused into copy_A/add_A/sub_A
 *  - Per-panel L1D-pinned 8 KB Bp / Yb (ZERO 64 KB Bp128 spill!)
 */
static _Alignas(64) float left[4096],right[1024],rows[64],cols[16];
static __attribute__((noinline)) void copy_A_128_xissp(const float *x,int lx,float *out,float *xi){
    for(int i=0;i<64;i+=4){
        __m256 acc=_mm256_setzero_ps();
        for(int k=0;k<64;k+=8){
            __m256 v0=_mm256_loadu_ps(x+(i+0)*lx+k);
            _mm256_store_ps(out+(i/4)*256+(k/8)*32+0*8+(k%8),v0);
            __m256 v1=_mm256_loadu_ps(x+(i+1)*lx+k);
            _mm256_store_ps(out+(i/4)*256+(k/8)*32+1*8+(k%8),v1);
            __m256 v2=_mm256_loadu_ps(x+(i+2)*lx+k);
            _mm256_store_ps(out+(i/4)*256+(k/8)*32+2*8+(k%8),v2);
            __m256 v3=_mm256_loadu_ps(x+(i+3)*lx+k);
            _mm256_store_ps(out+(i/4)*256+(k/8)*32+3*8+(k%8),v3);
            __m256 t01=_mm256_shuffle_ps(v0,v1,0xee),t23=_mm256_shuffle_ps(v2,v3,0xee);
            acc=_mm256_fmadd_ps(_mm256_shuffle_ps(t01,t23,0x88),_mm256_shuffle_ps(t01,t23,0xdd),acc);
        }
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1)));
    }
}
static __attribute__((noinline)) void pack_panel_ssp(const float * restrict Bcol, int ldb, float * restrict dst, float * restrict ne) {
    const float *b = Bcol;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (int g = 0; g < 16; ++g) {
        _mm256_store_ps(dst +  0, _mm256_loadu_ps(b + 0));           _mm256_store_ps(dst +  8, _mm256_loadu_ps(b + 8));
        _mm256_store_ps(dst + 16, _mm256_loadu_ps(b + ldb + 0));     _mm256_store_ps(dst + 24, _mm256_loadu_ps(b + ldb + 8));
        __m256 u0 = _mm256_loadu_ps(b + 2 * ldb + 0), u1 = _mm256_loadu_ps(b + 2 * ldb + 8);
        __m256 v0 = _mm256_loadu_ps(b + 3 * ldb + 0), v1 = _mm256_loadu_ps(b + 3 * ldb + 8);
        _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
        _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
        lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        b += 4 * ldb; dst += 64;
    }
    _mm256_store_ps(ne + 0, lo); _mm256_store_ps(ne + 8, hi);
}

#define TRK128_SWAP_ROW(ro, oa, c0, c1) \
    "vbroadcastss " #ro "+" #oa "(%[a]),   %%ymm12\n\t" \
    "vbroadcastss " #ro "+" #oa "+4(%[a]), %%ymm13\n\t" \
    "vaddps %%ymm8,  %%ymm12, %%ymm14\n\t" \
    "vaddps %%ymm9,  %%ymm12, %%ymm12\n\t" \
    "vaddps %%ymm10, %%ymm13, %%ymm15\n\t" \
    "vaddps %%ymm11, %%ymm13, %%ymm13\n\t" \
    "vfmadd231ps %%ymm15, %%ymm14, %%" c0 "\n\t" \
    "vfmadd231ps %%ymm13, %%ymm12, %%" c1 "\n\t"

#define SSP128_STEP(oa) \
    "vmovaps -128(%[bp]), %%ymm8\n\t" \
    "vmovaps  -96(%[bp]), %%ymm9\n\t" \
    "vbroadcastss    -64+" #oa "(%[a]), %%ymm12\n\t" \
    "vbroadcastss  -32+" #oa "(%[a]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss 0+" #oa "(%[a]), %%ymm14\n\t" \
    "vmovaps  -64(%[bp]), %%ymm10\n\t" \
    "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss 32+" #oa "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t" \
    "vmovaps  -32(%[bp]), %%ymm11\n\t" \
    "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t" \
    "vbroadcastss    -60+" #oa "(%[a]), %%ymm12\n\t" \
    "vbroadcastss  -28+" #oa "(%[a]), %%ymm13\n\t" \
    "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t" \
    "vbroadcastss 4+" #oa "(%[a]), %%ymm14\n\t" \
    "vmovaps   64(%[bp]), %%ymm8\n\t" \
    "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t" \
    "vbroadcastss 36+" #oa "(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t" \
    "vmovaps   96(%[bp]), %%ymm9\n\t" \
    "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t" \
    "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t" \
    "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t" \
    "vmovaps    0(%[bp]), %%ymm10\n\t" \
    "vmovaps   32(%[bp]), %%ymm11\n\t" \
    TRK128_SWAP_ROW(-64, oa + 8, "ymm0", "ymm1") \
    TRK128_SWAP_ROW(-32, oa + 8, "ymm2", "ymm3") \
    TRK128_SWAP_ROW(0, oa + 8, "ymm4", "ymm5") \
    TRK128_SWAP_ROW(32, oa + 8, "ymm6", "ymm7") \
    "addq $256, %[bp]\n\t"

#define SSP128_CORE \
    "vmovaps   0(%[ne]), %%ymm8\n\t" "vmovaps  32(%[ne]), %%ymm9\n\t" \
    "vbroadcastss  0(%[xp]), %%ymm12\n\t" "vbroadcastss  4(%[xp]), %%ymm13\n\t" \
    "vsubps %%ymm12, %%ymm8, %%ymm0\n\t" "vbroadcastss  8(%[xp]), %%ymm14\n\t" \
    "vsubps %%ymm12, %%ymm9, %%ymm1\n\t" "vbroadcastss 12(%[xp]), %%ymm15\n\t" \
    "vsubps %%ymm13, %%ymm8, %%ymm2\n\t" "vsubps %%ymm13, %%ymm9, %%ymm3\n\t" \
    "vsubps %%ymm14, %%ymm8, %%ymm4\n\t" "vsubps %%ymm14, %%ymm9, %%ymm5\n\t" \
    "vsubps %%ymm15, %%ymm8, %%ymm6\n\t" "vsubps %%ymm15, %%ymm9, %%ymm7\n\t" \
    "movq $4, %[gcnt]\n\t" ".p2align 5\n\t" "1:\n\t" \
    SSP128_STEP(0) \
    SSP128_STEP(16) \
    SSP128_STEP(128) \
    SSP128_STEP(144) \
    "addq $256, %[a]\n\t" "decq %[gcnt]\n\t" "jnz 1b\n\t"

static __attribute__((noinline)) void run_panel_store(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128+16, *bp = Bp + 32, *xp = xi;
    float *cp = Ccol;
    ptrdiff_t icnt = 16, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "subq $4096, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}


#endif
void challenge_gemm(const float *a,const float *b,float *c,int m,int n,int k){
#if defined(__AVX2__) && defined(__FMA__)
    if(m==64 && n==64 && k==64){
        copy_A_128_xissp(a,64,left,rows);
        for(int j=0;j<64;j+=16){
            pack_panel_ssp(b+j,64,right,cols);
            run_panel_store(left,right,c+j,64,rows,cols);
        }
        return;
    }
#endif
    gemm_fallback(a,b,c,m,n,k);
}
