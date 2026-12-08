/* Encodes only A21+A22 and B12-B11 per input quadrant. The outer recursion carries C12-C22 until the final decode. */
/* Four contiguous rows share a 8-depth stripe. Fused row packing carries the Winograd sums through both in-place left transforms. */
/* Davis. Based on tcb_dna #456, https://autoprize.org/api/submission?id=456. Outer recursion based on kosters #472, https://autoprize.org/api/submission?id=472.
   Pack one right panel at a time inside each leaf product. */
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
#define BP16_STRIDE (128 * 16 + 16)

static struct {
    float Xb[128 * 128];       float p0[16];
    float Acopy[128 * 128];    float p1[16];
    float Yb[8 * BP16_STRIDE]; float p2[16];
    float Bp[128 * 16];        float p3[16];
    float xi[128];             float p4[16];
    float neg_eta[16];
} ws256s4 __attribute__((aligned(64)));

static __attribute__((noinline)) void copy_A_128_xissp(const float *x,int lx,float *out,float *xi){
    for(int i=0;i<128;i+=4){
        __m256 acc=_mm256_setzero_ps();
        for(int k=0;k<128;k+=8){
            __m256 v0=_mm256_loadu_ps(x+(i+0)*lx+k);
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+0*8+(k%8),v0);
            __m256 v1=_mm256_loadu_ps(x+(i+1)*lx+k);
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+1*8+(k%8),v1);
            __m256 v2=_mm256_loadu_ps(x+(i+2)*lx+k);
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+2*8+(k%8),v2);
            __m256 v3=_mm256_loadu_ps(x+(i+3)*lx+k);
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+3*8+(k%8),v3);
            __m256 t01=_mm256_shuffle_ps(v0,v1,0xee),t23=_mm256_shuffle_ps(v2,v3,0xee);
            acc=_mm256_fmadd_ps(_mm256_shuffle_ps(t01,t23,0x88),_mm256_shuffle_ps(t01,t23,0xdd),acc);
        }
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1)));
    }
}
static __attribute__((noinline)) void sub_A_128_xissp(const float *x,int lx,const float *y,int ly,float *out,float *xi){
    for(int i=0;i<128;i+=4){
        __m256 acc=_mm256_setzero_ps();
        for(int k=0;k<128;k+=8){
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(x+(i+0)*lx+k),_mm256_loadu_ps(y+(i+0)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+0*8+(k%8),v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(x+(i+1)*lx+k),_mm256_loadu_ps(y+(i+1)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+1*8+(k%8),v1);
            __m256 v2=_mm256_sub_ps(_mm256_loadu_ps(x+(i+2)*lx+k),_mm256_loadu_ps(y+(i+2)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+2*8+(k%8),v2);
            __m256 v3=_mm256_sub_ps(_mm256_loadu_ps(x+(i+3)*lx+k),_mm256_loadu_ps(y+(i+3)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+3*8+(k%8),v3);
            __m256 t01=_mm256_shuffle_ps(v0,v1,0xee),t23=_mm256_shuffle_ps(v2,v3,0xee);
            acc=_mm256_fmadd_ps(_mm256_shuffle_ps(t01,t23,0x88),_mm256_shuffle_ps(t01,t23,0xdd),acc);
        }
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1)));
    }
}
static __attribute__((noinline)) void add_A_128_xissp(const float *x,int lx,const float *y,int ly,float *out,float *xi){
    for(int i=0;i<128;i+=4){
        __m256 acc=_mm256_setzero_ps();
        for(int k=0;k<128;k+=8){
            __m256 v0=_mm256_add_ps(_mm256_loadu_ps(x+(i+0)*lx+k),_mm256_loadu_ps(y+(i+0)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+0*8+(k%8),v0);
            __m256 v1=_mm256_add_ps(_mm256_loadu_ps(x+(i+1)*lx+k),_mm256_loadu_ps(y+(i+1)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+1*8+(k%8),v1);
            __m256 v2=_mm256_add_ps(_mm256_loadu_ps(x+(i+2)*lx+k),_mm256_loadu_ps(y+(i+2)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+2*8+(k%8),v2);
            __m256 v3=_mm256_add_ps(_mm256_loadu_ps(x+(i+3)*lx+k),_mm256_loadu_ps(y+(i+3)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+3*8+(k%8),v3);
            __m256 t01=_mm256_shuffle_ps(v0,v1,0xee),t23=_mm256_shuffle_ps(v2,v3,0xee);
            acc=_mm256_fmadd_ps(_mm256_shuffle_ps(t01,t23,0x88),_mm256_shuffle_ps(t01,t23,0xdd),acc);
        }
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1)));
    }
}
static __attribute__((noinline)) void sub_X_128(const float *x,int lx,const float *y,int ly,float *out,float *xi){
    for(int i=0;i<128;i+=4){
        __m256 acc=_mm256_setzero_ps();
        for(int k=0;k<128;k+=8){
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+0*8+(k%8)),_mm256_loadu_ps(y+(i+0)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+0*8+(k%8),v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+1*8+(k%8)),_mm256_loadu_ps(y+(i+1)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+1*8+(k%8),v1);
            __m256 v2=_mm256_sub_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+2*8+(k%8)),_mm256_loadu_ps(y+(i+2)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+2*8+(k%8),v2);
            __m256 v3=_mm256_sub_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+3*8+(k%8)),_mm256_loadu_ps(y+(i+3)*ly+k));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+3*8+(k%8),v3);
            __m256 t01=_mm256_shuffle_ps(v0,v1,0xee),t23=_mm256_shuffle_ps(v2,v3,0xee);
            acc=_mm256_fmadd_ps(_mm256_shuffle_ps(t01,t23,0x88),_mm256_shuffle_ps(t01,t23,0xdd),acc);
        }
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1)));
    }
}
static __attribute__((noinline)) void sub_Y_128(const float *x,int lx,const float *y,int ly,float *out,float *xi){
    for(int i=0;i<128;i+=4){
        __m256 acc=_mm256_setzero_ps();
        for(int k=0;k<128;k+=8){
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(x+(i+0)*lx+k),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+0*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+0*8+(k%8),v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(x+(i+1)*lx+k),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+1*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+1*8+(k%8),v1);
            __m256 v2=_mm256_sub_ps(_mm256_loadu_ps(x+(i+2)*lx+k),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+2*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+2*8+(k%8),v2);
            __m256 v3=_mm256_sub_ps(_mm256_loadu_ps(x+(i+3)*lx+k),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+3*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+3*8+(k%8),v3);
            __m256 t01=_mm256_shuffle_ps(v0,v1,0xee),t23=_mm256_shuffle_ps(v2,v3,0xee);
            acc=_mm256_fmadd_ps(_mm256_shuffle_ps(t01,t23,0x88),_mm256_shuffle_ps(t01,t23,0xdd),acc);
        }
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1)));
    }
}
static __attribute__((noinline)) void pack_panel_ssp(const float * restrict Bcol, int ldb, float * restrict dst, float * restrict ne) {
    const float *b = Bcol;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (int g = 0; g < 32; ++g) {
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

static __attribute__((noinline)) void sub_pack_panel_ssp(const float * restrict Xcol, int ldx, const float * restrict Ycol, int ldy, float * restrict dst, float * restrict ne) {
    const float *x = Xcol, *y = Ycol;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (int g = 0; g < 32; ++g) {
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(x + 0),       _mm256_loadu_ps(y + 0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(x + 8),       _mm256_loadu_ps(y + 8)));
        _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_loadu_ps(x + ldx + 0), _mm256_loadu_ps(y + ldy + 0)));
        _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_loadu_ps(x + ldx + 8), _mm256_loadu_ps(y + ldy + 8)));
        __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(x + 2 * ldx + 0), _mm256_loadu_ps(y + 2 * ldy + 0));
        __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(x + 2 * ldx + 8), _mm256_loadu_ps(y + 2 * ldy + 8));
        __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(x + 3 * ldx + 0), _mm256_loadu_ps(y + 3 * ldy + 0));
        __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(x + 3 * ldx + 8), _mm256_loadu_ps(y + 3 * ldy + 8));
        _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
        _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
        lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        x += 4 * ldx; y += 4 * ldy; dst += 64;
    }
    _mm256_store_ps(ne + 0, lo); _mm256_store_ps(ne + 8, hi);
}

static __attribute__((noinline)) void sub_row_minus_packed_ssp(const float * restrict Xcol, int ldx, float * restrict dst, float * restrict ne) {
    const float *x = Xcol;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (int g = 0; g < 32; ++g) {
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_loadu_ps(x + 0),       _mm256_load_ps(dst +  0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_loadu_ps(x + 8),       _mm256_load_ps(dst +  8)));
        _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_loadu_ps(x + ldx + 0), _mm256_load_ps(dst + 16)));
        _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_loadu_ps(x + ldx + 8), _mm256_load_ps(dst + 24)));
        __m256 u0 = _mm256_sub_ps(_mm256_loadu_ps(x + 2 * ldx + 0), _mm256_load_ps(dst + 32));
        __m256 u1 = _mm256_sub_ps(_mm256_loadu_ps(x + 2 * ldx + 8), _mm256_load_ps(dst + 40));
        __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(x + 3 * ldx + 0), _mm256_load_ps(dst + 48));
        __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(x + 3 * ldx + 8), _mm256_load_ps(dst + 56));
        _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
        _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
        lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        x += 4 * ldx; dst += 64;
    }
    _mm256_store_ps(ne + 0, lo); _mm256_store_ps(ne + 8, hi);
}

static __attribute__((noinline)) void sub_packed_minus_row_ssp(float * restrict dst, const float * restrict Ycol, int ldy, float * restrict ne) {
    const float *y = Ycol;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (int g = 0; g < 32; ++g) {
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_load_ps(dst +  0), _mm256_loadu_ps(y + 0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_load_ps(dst +  8), _mm256_loadu_ps(y + 8)));
        _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_load_ps(dst + 16), _mm256_loadu_ps(y + ldy + 0)));
        _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_load_ps(dst + 24), _mm256_loadu_ps(y + ldy + 8)));
        __m256 u0 = _mm256_sub_ps(_mm256_load_ps(dst + 32), _mm256_loadu_ps(y + 2 * ldy + 0));
        __m256 u1 = _mm256_sub_ps(_mm256_load_ps(dst + 40), _mm256_loadu_ps(y + 2 * ldy + 8));
        __m256 v0 = _mm256_sub_ps(_mm256_load_ps(dst + 48), _mm256_loadu_ps(y + 3 * ldy + 0));
        __m256 v1 = _mm256_sub_ps(_mm256_load_ps(dst + 56), _mm256_loadu_ps(y + 3 * ldy + 8));
        _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
        _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
        lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        y += 4 * ldy; dst += 64;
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
    "movq $8, %[gcnt]\n\t" ".p2align 5\n\t" "1:\n\t" \
    SSP128_STEP(0) \
    SSP128_STEP(16) \
    SSP128_STEP(128) \
    SSP128_STEP(144) \
    "addq $256, %[a]\n\t" "decq %[gcnt]\n\t" "jnz 1b\n\t"

static __attribute__((noinline)) void run_panel_store(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128+16, *bp = Bp + 32, *xp = xi;
    float *cp = Ccol;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}

static __attribute__((noinline)) void run_panel_sub(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128+16, *bp = Bp + 32, *xp = xi;
    float *cp = Ccol;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm0, %%ymm8, %%ymm0\n\t" "vsubps %%ymm1, %%ymm9, %%ymm1\n\t"
        "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm2, %%ymm8, %%ymm2\n\t" "vsubps %%ymm3, %%ymm9, %%ymm3\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm4, %%ymm8, %%ymm4\n\t" "vsubps %%ymm5, %%ymm9, %%ymm5\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm6, %%ymm8, %%ymm6\n\t" "vsubps %%ymm7, %%ymm9, %%ymm7\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}

static __attribute__((noinline)) void run_panel_addx(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne, const float * restrict Xcol) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128+16, *bp = Bp + 32, *xp = xi, *xsrc = Xcol;
    float *cp = Ccol;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vaddps    0(%[x]), %%ymm0, %%ymm0\n\t" "vaddps   32(%[x]), %%ymm1, %%ymm1\n\t"
        "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vaddps  512(%[x]), %%ymm2, %%ymm2\n\t" "vaddps  544(%[x]), %%ymm3, %%ymm3\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vaddps 1024(%[x]), %%ymm4, %%ymm4\n\t" "vaddps 1056(%[x]), %%ymm5, %%ymm5\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vaddps 1536(%[x]), %%ymm6, %%ymm6\n\t" "vaddps 1568(%[x]), %%ymm7, %%ymm7\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "addq $2048, %[x]\n\t" "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [x] "+&r"(xsrc), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}

static __attribute__((noinline)) void sub_packed_minus_row_to(const float * restrict base, float * restrict dst, const float * restrict Ycol, int ldy, float * restrict ne) {
    const float *y = Ycol;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (int g = 0; g < 32; ++g) {
        _mm256_store_ps(dst +  0, _mm256_sub_ps(_mm256_load_ps(base +  0), _mm256_loadu_ps(y + 0)));
        _mm256_store_ps(dst +  8, _mm256_sub_ps(_mm256_load_ps(base +  8), _mm256_loadu_ps(y + 8)));
        _mm256_store_ps(dst + 16, _mm256_sub_ps(_mm256_load_ps(base + 16), _mm256_loadu_ps(y + ldy + 0)));
        _mm256_store_ps(dst + 24, _mm256_sub_ps(_mm256_load_ps(base + 24), _mm256_loadu_ps(y + ldy + 8)));
        __m256 u0 = _mm256_sub_ps(_mm256_load_ps(base + 32), _mm256_loadu_ps(y + 2 * ldy + 0));
        __m256 u1 = _mm256_sub_ps(_mm256_load_ps(base + 40), _mm256_loadu_ps(y + 2 * ldy + 8));
        __m256 v0 = _mm256_sub_ps(_mm256_load_ps(base + 48), _mm256_loadu_ps(y + 3 * ldy + 0));
        __m256 v1 = _mm256_sub_ps(_mm256_load_ps(base + 56), _mm256_loadu_ps(y + 3 * ldy + 8));
        _mm256_store_ps(dst + 32, u0); _mm256_store_ps(dst + 40, u1);
        _mm256_store_ps(dst + 48, v0); _mm256_store_ps(dst + 56, v1);
        lo = _mm256_fnmadd_ps(u0, v0, lo); hi = _mm256_fnmadd_ps(u1, v1, hi);
        y += 4 * ldy; base += 64; dst += 64;
    }
    _mm256_store_ps(ne + 0, lo); _mm256_store_ps(ne + 8, hi);
}

static __attribute__((noinline)) void add_to_output(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128+16, *bp = Bp + 32, *xp = xi;
    float *cp = Ccol;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vaddps %%ymm0, %%ymm8, %%ymm0\n\t" "vaddps %%ymm1, %%ymm9, %%ymm1\n\t"
        "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vaddps %%ymm2, %%ymm8, %%ymm2\n\t" "vaddps %%ymm3, %%ymm9, %%ymm3\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vaddps %%ymm4, %%ymm8, %%ymm4\n\t" "vaddps %%ymm5, %%ymm9, %%ymm5\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vaddps %%ymm6, %%ymm8, %%ymm6\n\t" "vaddps %%ymm7, %%ymm9, %%ymm7\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}

static __attribute__((noinline)) void rank_minus_output(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128+16, *bp = Bp + 32, *xp = xi;
    float *cp = Ccol;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm8, %%ymm0, %%ymm0\n\t" "vsubps %%ymm9, %%ymm1, %%ymm1\n\t"
        "vmovups %%ymm0, 0(%[cp])\n\t" "vmovups %%ymm1, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm8, %%ymm2, %%ymm2\n\t" "vsubps %%ymm9, %%ymm3, %%ymm3\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t" "vmovups %%ymm3, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm8, %%ymm4, %%ymm4\n\t" "vsubps %%ymm9, %%ymm5, %%ymm5\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t" "vmovups %%ymm5, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "vmovups 0(%[cp]), %%ymm8\n\t" "vmovups 32(%[cp]), %%ymm9\n\t" "vsubps %%ymm8, %%ymm6, %%ymm6\n\t" "vsubps %%ymm9, %%ymm7, %%ymm7\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t" "vmovups %%ymm7, 32(%[cp])\n\t" "addq %[ldc], %[cp]\n\t"
        "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}

static __attribute__((noinline)) void combine_first_rank(const float * restrict A128, const float * restrict Bp, float * restrict Ccol, int ldc, const float * restrict xi, const float * restrict ne) {
    long ldc_b = (long)ldc * 4;
    const float *a = A128+16, *bp = Bp + 32, *xp = xi;
    float *cp=Ccol,*dp=Ccol+128*ldc;
    ptrdiff_t icnt = 32, gcnt = 0;
    __asm__ __volatile__ (
        ".p2align 5\n\t" "2:\n\t"
        SSP128_CORE
        "vmovups %%ymm0, 0(%[cp])\n\t"
        "vaddps 0(%[dp]), %%ymm0, %%ymm8\n\t"
        "vaddps 512(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 0(%[dp])\n\t"
        "vaddps 512(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 512(%[dp])\n\t"
        "vmovups %%ymm1, 32(%[cp])\n\t"
        "vaddps 32(%[dp]), %%ymm1, %%ymm8\n\t"
        "vaddps 544(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 32(%[dp])\n\t"
        "vaddps 544(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 544(%[dp])\n\t"
        "addq %[ldc], %[cp]\n\t"
        "addq %[ldc], %[dp]\n\t"
        "vmovups %%ymm2, 0(%[cp])\n\t"
        "vaddps 0(%[dp]), %%ymm2, %%ymm8\n\t"
        "vaddps 512(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 0(%[dp])\n\t"
        "vaddps 512(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 512(%[dp])\n\t"
        "vmovups %%ymm3, 32(%[cp])\n\t"
        "vaddps 32(%[dp]), %%ymm3, %%ymm8\n\t"
        "vaddps 544(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 32(%[dp])\n\t"
        "vaddps 544(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 544(%[dp])\n\t"
        "addq %[ldc], %[cp]\n\t"
        "addq %[ldc], %[dp]\n\t"
        "vmovups %%ymm4, 0(%[cp])\n\t"
        "vaddps 0(%[dp]), %%ymm4, %%ymm8\n\t"
        "vaddps 512(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 0(%[dp])\n\t"
        "vaddps 512(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 512(%[dp])\n\t"
        "vmovups %%ymm5, 32(%[cp])\n\t"
        "vaddps 32(%[dp]), %%ymm5, %%ymm8\n\t"
        "vaddps 544(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 32(%[dp])\n\t"
        "vaddps 544(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 544(%[dp])\n\t"
        "addq %[ldc], %[cp]\n\t"
        "addq %[ldc], %[dp]\n\t"
        "vmovups %%ymm6, 0(%[cp])\n\t"
        "vaddps 0(%[dp]), %%ymm6, %%ymm8\n\t"
        "vaddps 512(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 0(%[dp])\n\t"
        "vaddps 512(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 512(%[dp])\n\t"
        "vmovups %%ymm7, 32(%[cp])\n\t"
        "vaddps 32(%[dp]), %%ymm7, %%ymm8\n\t"
        "vaddps 544(%[cp]), %%ymm8, %%ymm8\n\t"
        "vmovups %%ymm8, 32(%[dp])\n\t"
        "vaddps 544(%[dp]), %%ymm8, %%ymm9\n\t"
        "vmovups %%ymm9, 544(%[dp])\n\t"
        "addq %[ldc], %[cp]\n\t"
        "addq %[ldc], %[dp]\n\t"
        "subq $8192, %[bp]\n\t" "addq $16, %[xp]\n\t"
        "decq %[icnt]\n\t" "jnz 2b\n\t"
        : [dp] "+&r"(dp), [a] "+&r"(a), [bp] "+&r"(bp), [cp] "+&r"(cp), [xp] "+&r"(xp), [icnt] "+&r"(icnt), [gcnt] "+&r"(gcnt)
        : [ldc] "r"(ldc_b), [ne] "r"(ne)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
    );
}

typedef struct {const float *v;int ld;} view;
static _Alignas(64) float second_xi[128], second_eta[16];
static __attribute__((noinline)) void early_pair(view a,view b,view c,int col,float *persistent,float *temporary,float *eta1,float *eta2){
    __m256 e0=_mm256_setzero_ps(),e1=e0,f0=e0,f1=e0;
    for(int k=0;k<128;k+=4){
        __m256 y00=_mm256_loadu_ps(a.v+(k+0)*a.ld+col+0)-_mm256_loadu_ps(b.v+(k+0)*b.ld+col+0),z00=y00-_mm256_loadu_ps(c.v+(k+0)*c.ld+col+0);
        _mm256_store_ps(persistent+(k+0)*16+0,y00);_mm256_store_ps(temporary+(k+0)*16+0,z00);
        __m256 y01=_mm256_loadu_ps(a.v+(k+0)*a.ld+col+8)-_mm256_loadu_ps(b.v+(k+0)*b.ld+col+8),z01=y01-_mm256_loadu_ps(c.v+(k+0)*c.ld+col+8);
        _mm256_store_ps(persistent+(k+0)*16+8,y01);_mm256_store_ps(temporary+(k+0)*16+8,z01);
        __m256 y10=_mm256_loadu_ps(a.v+(k+1)*a.ld+col+0)-_mm256_loadu_ps(b.v+(k+1)*b.ld+col+0),z10=y10-_mm256_loadu_ps(c.v+(k+1)*c.ld+col+0);
        _mm256_store_ps(persistent+(k+1)*16+0,y10);_mm256_store_ps(temporary+(k+1)*16+0,z10);
        __m256 y11=_mm256_loadu_ps(a.v+(k+1)*a.ld+col+8)-_mm256_loadu_ps(b.v+(k+1)*b.ld+col+8),z11=y11-_mm256_loadu_ps(c.v+(k+1)*c.ld+col+8);
        _mm256_store_ps(persistent+(k+1)*16+8,y11);_mm256_store_ps(temporary+(k+1)*16+8,z11);
        __m256 y20=_mm256_loadu_ps(a.v+(k+2)*a.ld+col+0)-_mm256_loadu_ps(b.v+(k+2)*b.ld+col+0),z20=y20-_mm256_loadu_ps(c.v+(k+2)*c.ld+col+0);
        _mm256_store_ps(persistent+(k+2)*16+0,y20);_mm256_store_ps(temporary+(k+2)*16+0,z20);
        __m256 y21=_mm256_loadu_ps(a.v+(k+2)*a.ld+col+8)-_mm256_loadu_ps(b.v+(k+2)*b.ld+col+8),z21=y21-_mm256_loadu_ps(c.v+(k+2)*c.ld+col+8);
        _mm256_store_ps(persistent+(k+2)*16+8,y21);_mm256_store_ps(temporary+(k+2)*16+8,z21);
        __m256 y30=_mm256_loadu_ps(a.v+(k+3)*a.ld+col+0)-_mm256_loadu_ps(b.v+(k+3)*b.ld+col+0),z30=y30-_mm256_loadu_ps(c.v+(k+3)*c.ld+col+0);
        _mm256_store_ps(persistent+(k+3)*16+0,y30);_mm256_store_ps(temporary+(k+3)*16+0,z30);
        e0=_mm256_fnmadd_ps(y20,y30,e0);f0=_mm256_fnmadd_ps(z20,z30,f0);
        __m256 y31=_mm256_loadu_ps(a.v+(k+3)*a.ld+col+8)-_mm256_loadu_ps(b.v+(k+3)*b.ld+col+8),z31=y31-_mm256_loadu_ps(c.v+(k+3)*c.ld+col+8);
        _mm256_store_ps(persistent+(k+3)*16+8,y31);_mm256_store_ps(temporary+(k+3)*16+8,z31);
        e1=_mm256_fnmadd_ps(y21,y31,e1);f1=_mm256_fnmadd_ps(z21,z31,f1);
    }
    _mm256_store_ps(eta1,e0);_mm256_store_ps(eta1+8,e1);_mm256_store_ps(eta2,f0);_mm256_store_ps(eta2+8,f1);
}
static __attribute__((noinline)) void late_pair(view g,int col,float *persistent,float *temporary,float *eta1,float *eta2){
    __m256 e0=_mm256_setzero_ps(),e1=e0,f0=e0,f1=e0;
    for(int k=0;k<128;k+=4){
        __m256 z00=_mm256_loadu_ps(g.v+(k+0)*g.ld+col+0),y00=_mm256_load_ps(persistent+(k+0)*16+0)-z00;
        _mm256_store_ps(persistent+(k+0)*16+0,y00);_mm256_store_ps(temporary+(k+0)*16+0,z00);
        __m256 z01=_mm256_loadu_ps(g.v+(k+0)*g.ld+col+8),y01=_mm256_load_ps(persistent+(k+0)*16+8)-z01;
        _mm256_store_ps(persistent+(k+0)*16+8,y01);_mm256_store_ps(temporary+(k+0)*16+8,z01);
        __m256 z10=_mm256_loadu_ps(g.v+(k+1)*g.ld+col+0),y10=_mm256_load_ps(persistent+(k+1)*16+0)-z10;
        _mm256_store_ps(persistent+(k+1)*16+0,y10);_mm256_store_ps(temporary+(k+1)*16+0,z10);
        __m256 z11=_mm256_loadu_ps(g.v+(k+1)*g.ld+col+8),y11=_mm256_load_ps(persistent+(k+1)*16+8)-z11;
        _mm256_store_ps(persistent+(k+1)*16+8,y11);_mm256_store_ps(temporary+(k+1)*16+8,z11);
        __m256 z20=_mm256_loadu_ps(g.v+(k+2)*g.ld+col+0),y20=_mm256_load_ps(persistent+(k+2)*16+0)-z20;
        _mm256_store_ps(persistent+(k+2)*16+0,y20);_mm256_store_ps(temporary+(k+2)*16+0,z20);
        __m256 z21=_mm256_loadu_ps(g.v+(k+2)*g.ld+col+8),y21=_mm256_load_ps(persistent+(k+2)*16+8)-z21;
        _mm256_store_ps(persistent+(k+2)*16+8,y21);_mm256_store_ps(temporary+(k+2)*16+8,z21);
        __m256 z30=_mm256_loadu_ps(g.v+(k+3)*g.ld+col+0),y30=_mm256_load_ps(persistent+(k+3)*16+0)-z30;
        _mm256_store_ps(persistent+(k+3)*16+0,y30);_mm256_store_ps(temporary+(k+3)*16+0,z30);
        e0=_mm256_fnmadd_ps(y20,y30,e0);f0=_mm256_fnmadd_ps(z20,z30,f0);
        __m256 z31=_mm256_loadu_ps(g.v+(k+3)*g.ld+col+8),y31=_mm256_load_ps(persistent+(k+3)*16+8)-z31;
        _mm256_store_ps(persistent+(k+3)*16+8,y31);_mm256_store_ps(temporary+(k+3)*16+8,z31);
        e1=_mm256_fnmadd_ps(y21,y31,e1);f1=_mm256_fnmadd_ps(z21,z31,f1);
    }
    _mm256_store_ps(eta1,e0);_mm256_store_ps(eta1+8,e1);_mm256_store_ps(eta2,f0);_mm256_store_ps(eta2+8,f1);
}
static __attribute__((noinline)) void inner(const view *A,const view *B,float *C,int ldc){
    float *c11=C,*c12=C+128,*c21=C+128*ldc,*c22=c21+128;
    sub_A_128_xissp(A[2].v,A[2].ld,A[0].v,A[0].ld,ws256s4.Xb,ws256s4.xi);
    sub_Y_128(A[3].v,A[3].ld,ws256s4.Xb,128,ws256s4.Acopy,second_xi);
    for(int j=0;j<8;++j){float *yp=ws256s4.Yb+j*BP16_STRIDE;
        early_pair(B[3],B[1],B[0],j*16,yp,ws256s4.Bp,ws256s4.neg_eta,second_eta);
        run_panel_store(ws256s4.Xb,yp,c21+j*16,ldc,ws256s4.xi,ws256s4.neg_eta);
        run_panel_store(ws256s4.Acopy,ws256s4.Bp,c12+j*16,ldc,second_xi,second_eta);
    }
    copy_A_128_xissp(A[2].v,A[2].ld,ws256s4.Acopy,ws256s4.xi);
    for(int j=0;j<8;++j){
        float *yp=ws256s4.Yb+j*BP16_STRIDE;
        pack_panel_ssp(B[1].v+16*j,B[1].ld,ws256s4.Bp,ws256s4.neg_eta);
        run_panel_store(ws256s4.Acopy,ws256s4.Bp,c22+j*16,ldc,ws256s4.xi,ws256s4.neg_eta);
    }
    copy_A_128_xissp(A[0].v,A[0].ld,ws256s4.Acopy,ws256s4.xi);
    for(int j=0;j<8;++j){
        float *yp=ws256s4.Yb+j*BP16_STRIDE;
        pack_panel_ssp(B[0].v+16*j,B[0].ld,ws256s4.Bp,ws256s4.neg_eta);
        combine_first_rank(ws256s4.Acopy,ws256s4.Bp,c11+j*16,ldc,ws256s4.xi,ws256s4.neg_eta);
    }
    sub_Y_128(A[1].v,A[1].ld,ws256s4.Xb,128,ws256s4.Acopy,ws256s4.xi);
    for(int j=0;j<8;++j){
        float *yp=ws256s4.Yb+j*BP16_STRIDE;
        pack_panel_ssp(B[3].v+16*j,B[3].ld,ws256s4.Bp,ws256s4.neg_eta);
        rank_minus_output(ws256s4.Acopy,ws256s4.Bp,c12+j*16,ldc,ws256s4.xi,ws256s4.neg_eta);
    }
    copy_A_128_xissp(A[3].v,A[3].ld,ws256s4.Acopy,ws256s4.xi);
    copy_A_128_xissp(A[1].v,A[1].ld,ws256s4.Xb,second_xi);
    for(int j=0;j<8;++j){float *yp=ws256s4.Yb+j*BP16_STRIDE;
        late_pair(B[2],j*16,yp,ws256s4.Bp,ws256s4.neg_eta,second_eta);
        run_panel_sub(ws256s4.Acopy,yp,c21+j*16,ldc,ws256s4.xi,ws256s4.neg_eta);
        add_to_output(ws256s4.Xb,ws256s4.Bp,c11+j*16,ldc,second_xi,second_eta);
    }
}
enum {Z=128*128, PITCH=128*128+16};
static _Alignas(64) struct {float left[4*PITCH],right[4*PITCH],x[4*PITCH],y[4*PITCH],p1[256*256];} basis;
static __attribute__((noinline)) void rank_diff(view x,view y,float *o){
    for(int i=0;i<128;++i)for(int j=0;j<128;++j)o[i*128+j]=x.v[i*x.ld+j]-y.v[i*y.ld+j];
}
static __attribute__((noinline)) void rank_sum(view x,view y,float *o){
    for(int i=0;i<128;++i)for(int j=0;j<128;++j)o[i*128+j]=x.v[i*x.ld+j]+y.v[i*y.ld+j];
}
static void strassen_512(const float *A,const float *B,float *C){
    view a[4][4],b[4][4],x[4],y[4];
    float *c11=C,*c12=C+256,*c21=C+256*512,*c22=c21+256;
    for(int q=0;q<4;++q){
        x[q]=(view){basis.x+q*PITCH,128};y[q]=(view){basis.y+q*PITCH,128};
        for(int r=0;r<4;++r){
            int t=((q/2)*256+(r/2)*128)*512+(q%2)*256+(r%2)*128;
            a[q][r]=(view){A+t,512};b[q][r]=(view){B+t,512};
        }
        a[q][2]=(view){basis.left+q*PITCH,128};b[q][1]=(view){basis.right+q*PITCH,128};
    }
    for(int i=0;i<128;++i)for(int j=0;j<128;j+=8){int t=i*512+j,p=i*128+j;
        __m256 l0=_mm256_loadu_ps(A+t+65536)+_mm256_loadu_ps(A+t+65664);
        __m256 b0=_mm256_loadu_ps(B+t+128)-_mm256_loadu_ps(B+t+0);
        __m256 l1=_mm256_loadu_ps(A+t+65792)+_mm256_loadu_ps(A+t+65920);
        __m256 b1=_mm256_loadu_ps(B+t+384)-_mm256_loadu_ps(B+t+256);
        __m256 l2=_mm256_loadu_ps(A+t+196608)+_mm256_loadu_ps(A+t+196736);
        __m256 b2=_mm256_loadu_ps(B+t+131200)-_mm256_loadu_ps(B+t+131072);
        __m256 l3=_mm256_loadu_ps(A+t+196864)+_mm256_loadu_ps(A+t+196992);
        __m256 b3=_mm256_loadu_ps(B+t+131456)-_mm256_loadu_ps(B+t+131328);
        _mm256_store_ps(basis.left+0*PITCH+p,l0);
        _mm256_store_ps(basis.right+0*PITCH+p,b0);
        _mm256_store_ps(basis.left+1*PITCH+p,l1);
        _mm256_store_ps(basis.right+1*PITCH+p,b1-b0);
        _mm256_store_ps(basis.left+2*PITCH+p,l2+l3);
        _mm256_store_ps(basis.right+2*PITCH+p,b2);
        _mm256_store_ps(basis.left+3*PITCH+p,l3);
        _mm256_store_ps(basis.right+3*PITCH+p,b3);
        _mm256_store_ps(basis.x+2*PITCH+p,l0-l2);_mm256_store_ps(basis.y+PITCH+p,b3-b1);
    }
    for(int j=0;j<4;++j){if(j!=2)rank_diff(a[0][j],a[2][j],basis.x+j*PITCH);if(j!=1)rank_diff(b[3][j],b[1][j],basis.y+j*PITCH);}
    inner(x,y,c21,512);
    for(int j=0;j<4;++j){if(j!=2)rank_sum(a[2][j],a[3][j],basis.x+j*PITCH);if(j!=1)rank_diff(b[1][j],b[0][j],basis.y+j*PITCH);}
    x[2]=a[2][2];y[1]=b[1][1];
    inner(x,y,c22,512);
    for(int j=0;j<4;++j){rank_diff(x[j],a[0][j],basis.x+j*PITCH);rank_diff(b[3][j],y[j],basis.y+j*PITCH);}
    x[2]=(view){basis.x+2*PITCH,128};y[1]=(view){basis.y+PITCH,128};
    inner(x,y,c12,512);
    for(int j=0;j<4;++j)rank_diff(a[1][j],x[j],basis.x+j*PITCH);
    inner(x,b[3],c11,512);
    inner(a[0],b[0],basis.p1,256);
    for(int j=0;j<4;++j)rank_diff(y[j],b[2][j],basis.y+j*PITCH);
    for(int i=0;i<256;++i)for(int j=0;j<256;++j){
        int o=i*512+j;float u2=basis.p1[i*256+j]+c12[o],u3=u2+c21[o],p5=c22[o];
        c21[o]=u3;c22[o]=u3+p5;c12[o]=(u2+p5)+c11[o];
    }
    inner(a[3],y,c11,512);
    inner(a[1],b[2],basis.y,256);
    for(int i=0;i<256;++i)for(int j=0;j<256;++j){int o=i*512+j,t=i*256+j;c21[o]-=c11[o];c11[o]=basis.p1[t]+basis.y[t];}
    for(int q=0;q<4;++q){float *t=C+(q/2)*256*512+(q%2)*256;for(int i=0;i<128;++i)for(int j=0;j<128;++j)t[i*512+j+128]+=t[(i+128)*512+j+128];}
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
