/* Davis, guarded single-thread FP32 Strassen matrix multiplication.
 * Based on Davis #525 and #540 and the mixed leaf from tcb_dna #456;
 * the 512 outer recursion follows kosters #472.
 * https://autoprize.org/api/submission?id=525
 * https://autoprize.org/api/submission?id=540
 * https://autoprize.org/api/submission?id=456
 * https://autoprize.org/api/submission?id=472
 * Complete input range reductions share the original packing loads. Rare
 * ill-conditioned inputs reuse a contraction-coordinate range certificate.
 * Scratch is private to the calling thread and refreshed on every call.
 */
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
/* The inner 256-square Strassen step evaluates seven 128-square products.
   Its mixed dot-product kernel keeps the original summation order. */
#define BP16_STRIDE (128 * 16 + 16)

typedef struct {
    float Xb[128 * 128];       float p0[16];
    float Acopy[128 * 128];    float p1[16];
    float Yb[8 * BP16_STRIDE]; float p2[16];
    float Bp[128 * 16];        float p3[16];
    float xi[128];             float p4[16];
    float neg_eta[16];
} Scratch256;
static _Thread_local _Alignas(64) Scratch256 local_inner;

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

static __attribute__((noinline)) void strassen_256(const float *A,int lda,const float *B,int ldb,float *C,int ldc, Scratch256 *restrict inner){
        const float *A11 = A, *A12 = A + 128, *A21 = A + 128 * lda, *A22 = A21 + 128;
        const float *B11 = B, *B12 = B + 128, *B21 = B + 128 * ldb, *B22 = B21 + 128;
        float *C11 = C, *C12 = C + 128, *C21 = C + 128 * ldc, *C22 = C21 + 128;

        sub_A_128_xissp(A11, lda, A21, lda, inner->Xb, inner->xi);
        for (int jb = 0; jb < 8; ++jb) {
            sub_pack_panel_ssp(B22 + jb * 16, ldb, B12 + jb * 16, ldb, inner->Bp, inner->neg_eta);
            run_panel_store(inner->Xb, inner->Bp, C21 + jb * 16, ldc, inner->xi, inner->neg_eta);
        }

        add_A_128_xissp(A21, lda, A22, lda, inner->Xb, inner->xi);
        for (int jb = 0; jb < 8; ++jb) {
            float *yp = inner->Yb + jb * BP16_STRIDE;
            sub_pack_panel_ssp(B12 + jb * 16, ldb, B11 + jb * 16, ldb, yp, inner->neg_eta);
            run_panel_store(inner->Xb, yp, C22 + jb * 16, ldc, inner->xi, inner->neg_eta);
        }

        sub_X_128(inner->Xb, 128, A11, lda, inner->Xb, inner->xi);
        for (int jb = 0; jb < 8; ++jb) {
            float *yp = inner->Yb + jb * BP16_STRIDE;
            sub_row_minus_packed_ssp(B22 + jb * 16, ldb, yp, inner->neg_eta);
            run_panel_store(inner->Xb, yp, C12 + jb * 16, ldc, inner->xi, inner->neg_eta);
        }

        sub_Y_128(A12, lda, inner->Xb, 128, inner->Xb, inner->xi);
        for (int jb = 0; jb < 8; ++jb) {
            pack_panel_ssp(B22 + jb * 16, ldb, inner->Bp, inner->neg_eta);
            run_panel_store(inner->Xb, inner->Bp, C11 + jb * 16, ldc, inner->xi, inner->neg_eta);
        }

        copy_A_128_xissp(A11, lda, inner->Acopy, inner->xi);
        for (int jb = 0; jb < 8; ++jb) {
            pack_panel_ssp(B11 + jb * 16, ldb, inner->Bp, inner->neg_eta);
            run_panel_store(inner->Acopy, inner->Bp, inner->Xb + jb * 16, 128, inner->xi, inner->neg_eta);
        }

        for (int i = 0; i < 128; ++i) {
            const float *x = inner->Xb + (size_t)i * 128;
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

        copy_A_128_xissp(A22, lda, inner->Acopy, inner->xi);
        for (int jb = 0; jb < 8; ++jb) {
            float *yp = inner->Yb + jb * BP16_STRIDE;
            sub_packed_minus_row_ssp(yp, B21 + jb * 16, ldb, inner->neg_eta);
            run_panel_sub(inner->Acopy, yp, C21 + jb * 16, ldc, inner->xi, inner->neg_eta);
        }

        copy_A_128_xissp(A12, lda, inner->Acopy, inner->xi);
        for (int jb = 0; jb < 8; ++jb) {
            pack_panel_ssp(B21 + jb * 16, ldb, inner->Bp, inner->neg_eta);
            run_panel_addx(inner->Acopy, inner->Bp, C11 + jb * 16, ldc, inner->xi, inner->neg_eta, inner->Xb + jb * 16);
        }
}

typedef struct { float Xb0[256*256]; float pad[16]; float Yb0[256*256]; } Scratch512;
static _Thread_local _Alignas(64) Scratch512 local_outer;
static void strassen_512(const float * restrict A, const float * restrict B, float * restrict C, Scratch256 *restrict inner, Scratch512 *restrict outer) {
    const int lda = 512, ldb = 512, ldc = 512;
    const float *A11 = A, *A12 = A + 256, *A21 = A + 256 * 512, *A22 = A21 + 256;
    const float *B11 = B, *B12 = B + 256, *B21 = B + 256 * 512, *B22 = B21 + 256;
    float *C11 = C, *C12 = C + 256, *C21 = C + 256 * 512, *C22 = C21 + 256;

    for (int i = 0; i < 256; ++i) {
        const float *a11 = A11 + i * 512, *a21 = A21 + i * 512;
        const float *b22 = B22 + i * 512, *b12 = B12 + i * 512;
        float *xb = outer->Xb0 + i * 256, *yb = outer->Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_sub_ps(_mm256_loadu_ps(a11 + j),     _mm256_loadu_ps(a21 + j)));
            _mm256_store_ps(xb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(a11 + j + 8), _mm256_loadu_ps(a21 + j + 8)));
            _mm256_store_ps(yb + j,     _mm256_sub_ps(_mm256_loadu_ps(b22 + j),     _mm256_loadu_ps(b12 + j)));
            _mm256_store_ps(yb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(b22 + j + 8), _mm256_loadu_ps(b12 + j + 8)));
        }
    }
    strassen_256(outer->Xb0, 256, outer->Yb0, 256, C21, ldc,inner);

    for (int i = 0; i < 256; ++i) {
        const float *a21 = A21 + i * 512, *a22 = A22 + i * 512;
        const float *b12 = B12 + i * 512, *b11 = B11 + i * 512;
        float *xb = outer->Xb0 + i * 256, *yb = outer->Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_add_ps(_mm256_loadu_ps(a21 + j),     _mm256_loadu_ps(a22 + j)));
            _mm256_store_ps(xb + j + 8, _mm256_add_ps(_mm256_loadu_ps(a21 + j + 8), _mm256_loadu_ps(a22 + j + 8)));
            _mm256_store_ps(yb + j,     _mm256_sub_ps(_mm256_loadu_ps(b12 + j),     _mm256_loadu_ps(b11 + j)));
            _mm256_store_ps(yb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(b12 + j + 8), _mm256_loadu_ps(b11 + j + 8)));
        }
    }
    strassen_256(outer->Xb0, 256, outer->Yb0, 256, C22, ldc,inner);

    for (int i = 0; i < 256; ++i) {
        const float *a11 = A11 + i * 512, *b22 = B22 + i * 512;
        float *xb = outer->Xb0 + i * 256, *yb = outer->Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_sub_ps(_mm256_load_ps(xb + j),     _mm256_loadu_ps(a11 + j)));
            _mm256_store_ps(xb + j + 8, _mm256_sub_ps(_mm256_load_ps(xb + j + 8), _mm256_loadu_ps(a11 + j + 8)));
            _mm256_store_ps(yb + j,     _mm256_sub_ps(_mm256_loadu_ps(b22 + j),     _mm256_load_ps(yb + j)));
            _mm256_store_ps(yb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(b22 + j + 8), _mm256_load_ps(yb + j + 8)));
        }
    }
    strassen_256(outer->Xb0, 256, outer->Yb0, 256, C12, ldc,inner);

    for (int i = 0; i < 256; ++i) {
        const float *a12 = A12 + i * 512;
        float *xb = outer->Xb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_sub_ps(_mm256_loadu_ps(a12 + j),     _mm256_load_ps(xb + j)));
            _mm256_store_ps(xb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(a12 + j + 8), _mm256_load_ps(xb + j + 8)));
        }
    }
    strassen_256(outer->Xb0, 256, B22, ldb, C11, ldc,inner);

    strassen_256(A11, lda, B11, ldb, outer->Xb0, 256,inner);

    for (int i = 0; i < 256; ++i) {
        const float *x = outer->Xb0 + (size_t)i * 256;
        const float *bs = B21 + (size_t)i * 512;
        float *t4 = outer->Yb0 + (size_t)i * 256;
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

    strassen_256(A22, lda, outer->Yb0, 256, C11, ldc,inner);
    strassen_256(A12, lda, B21, ldb, outer->Yb0, 256,inner);

    for (int i = 0; i < 256; ++i) {
        const float *x = outer->Xb0 + (size_t)i * 256, *y = outer->Yb0 + (size_t)i * 256;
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

/* Fold the raw input vectors already loaded by the packing loop. */
static inline __attribute__((always_inline)) __m256 read_range(const float *p,__m256i *state){
    __m256 x=_mm256_loadu_ps(p);
    *state=_mm256_max_epu32(*state,_mm256_and_si256(_mm256_set1_epi32(0x7fffffff),_mm256_castps_si256(x))); return x;
}
static inline unsigned finish_range(__m256i z){
    __m128i v=_mm_max_epu32(_mm256_castsi256_si128(z),_mm256_extracti128_si256(z,1));
    v=_mm_max_epu32(v,_mm_shuffle_epi32(v,0x4e));v=_mm_max_epu32(v,_mm_shuffle_epi32(v,0xb1));
    return (unsigned)_mm_cvtsi128_si32(v);
}
static void ranged_512(const float * restrict A, const float * restrict B, float * restrict C,unsigned bounds[2], Scratch256 *restrict inner, Scratch512 *restrict outer) {
    __m256i za=_mm256_setzero_si256(),zb=za;
    const int lda = 512, ldb = 512, ldc = 512;
    const float *A11 = A, *A12 = A + 256, *A21 = A + 256 * 512, *A22 = A21 + 256;
    const float *B11 = B, *B12 = B + 256, *B21 = B + 256 * 512, *B22 = B21 + 256;
    float *C11 = C, *C12 = C + 256, *C21 = C + 256 * 512, *C22 = C21 + 256;

    for (int i = 0; i < 256; ++i) {
        const float *a11 = A11 + i * 512, *a21 = A21 + i * 512;
        const float *b22 = B22 + i * 512, *b12 = B12 + i * 512;
        float *xb = outer->Xb0 + i * 256, *yb = outer->Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_sub_ps(read_range(a11 + j,&za),     read_range(a21 + j,&za)));
            _mm256_store_ps(xb + j + 8, _mm256_sub_ps(read_range(a11 + j + 8,&za), read_range(a21 + j + 8,&za)));
            _mm256_store_ps(yb + j,     _mm256_sub_ps(read_range(b22 + j,&zb),     read_range(b12 + j,&zb)));
            _mm256_store_ps(yb + j + 8, _mm256_sub_ps(read_range(b22 + j + 8,&zb), read_range(b12 + j + 8,&zb)));
        }
    }
    strassen_256(outer->Xb0, 256, outer->Yb0, 256, C21, ldc,inner);

    for (int i = 0; i < 256; ++i) {
        const float *a21 = A21 + i * 512, *a22 = A22 + i * 512;
        const float *b12 = B12 + i * 512, *b11 = B11 + i * 512;
        float *xb = outer->Xb0 + i * 256, *yb = outer->Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_add_ps(_mm256_loadu_ps(a21 + j),     read_range(a22 + j,&za)));
            _mm256_store_ps(xb + j + 8, _mm256_add_ps(_mm256_loadu_ps(a21 + j + 8), read_range(a22 + j + 8,&za)));
            _mm256_store_ps(yb + j,     _mm256_sub_ps(_mm256_loadu_ps(b12 + j),     read_range(b11 + j,&zb)));
            _mm256_store_ps(yb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(b12 + j + 8), read_range(b11 + j + 8,&zb)));
        }
    }
    strassen_256(outer->Xb0, 256, outer->Yb0, 256, C22, ldc,inner);

    for (int i = 0; i < 256; ++i) {
        const float *a11 = A11 + i * 512, *b22 = B22 + i * 512;
        float *xb = outer->Xb0 + i * 256, *yb = outer->Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_sub_ps(_mm256_load_ps(xb + j),     _mm256_loadu_ps(a11 + j)));
            _mm256_store_ps(xb + j + 8, _mm256_sub_ps(_mm256_load_ps(xb + j + 8), _mm256_loadu_ps(a11 + j + 8)));
            _mm256_store_ps(yb + j,     _mm256_sub_ps(_mm256_loadu_ps(b22 + j),     _mm256_load_ps(yb + j)));
            _mm256_store_ps(yb + j + 8, _mm256_sub_ps(_mm256_loadu_ps(b22 + j + 8), _mm256_load_ps(yb + j + 8)));
        }
    }
    strassen_256(outer->Xb0, 256, outer->Yb0, 256, C12, ldc,inner);

    for (int i = 0; i < 256; ++i) {
        const float *a12 = A12 + i * 512;
        float *xb = outer->Xb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(xb + j,     _mm256_sub_ps(read_range(a12 + j,&za),     _mm256_load_ps(xb + j)));
            _mm256_store_ps(xb + j + 8, _mm256_sub_ps(read_range(a12 + j + 8,&za), _mm256_load_ps(xb + j + 8)));
        }
    }
    strassen_256(outer->Xb0, 256, B22, ldb, C11, ldc,inner);

    strassen_256(A11, lda, B11, ldb, outer->Xb0, 256,inner);

    for (int i = 0; i < 256; ++i) {
        const float *x = outer->Xb0 + (size_t)i * 256;
        const float *bs = B21 + (size_t)i * 512;
        float *t4 = outer->Yb0 + (size_t)i * 256;
        float *c11 = C11 + (size_t)i * ldc, *c12 = C12 + (size_t)i * ldc;
        float *c21 = C21 + (size_t)i * ldc, *c22 = C22 + (size_t)i * ldc;
        for (int j = 0; j < 256; j += 16) {
            _mm256_store_ps(t4 + j,     _mm256_sub_ps(_mm256_load_ps(t4 + j),     read_range(bs + j,&zb)));
            _mm256_store_ps(t4 + j + 8, _mm256_sub_ps(_mm256_load_ps(t4 + j + 8), read_range(bs + j + 8,&zb)));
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

    strassen_256(A22, lda, outer->Yb0, 256, C11, ldc,inner);
    strassen_256(A12, lda, B21, ldb, outer->Yb0, 256,inner);

    for (int i = 0; i < 256; ++i) {
        const float *x = outer->Xb0 + (size_t)i * 256, *y = outer->Yb0 + (size_t)i * 256;
        float *c11 = C11 + (size_t)i * ldc, *c21 = C21 + (size_t)i * ldc;
        for (int j = 0; j < 256; j += 16) {
            __m256 p4a = _mm256_loadu_ps(c11 + j);
            __m256 p4b = _mm256_loadu_ps(c11 + j + 8);
            _mm256_storeu_ps(c21 + j,     _mm256_sub_ps(_mm256_loadu_ps(c21 + j),     p4a));
            _mm256_storeu_ps(c21 + j + 8, _mm256_sub_ps(_mm256_loadu_ps(c21 + j + 8), p4b));
            _mm256_storeu_ps(c11 + j,     _mm256_add_ps(_mm256_load_ps(x + j),     _mm256_load_ps(y + j)));
            _mm256_storeu_ps(c11 + j + 8, _mm256_add_ps(_mm256_load_ps(x + j + 8), _mm256_load_ps(y + j + 8)));
        }
    }    bounds[0]=finish_range(za);bounds[1]=finish_range(zb);
}
#endif


#if defined(__AVX2__) && defined(__FMA__)
enum { DIM=512, COUNT=DIM*DIM };
static _Thread_local _Alignas(64) float balanced_a[COUNT],balanced_b[COUNT];

static inline unsigned max_bits(const float *p){
    __m256i z=_mm256_setzero_si256(),x=z,y=z,w=z,abs=_mm256_set1_epi32(0x7fffffff);
    for(int i=0;i<COUNT;i+=32){
        z=_mm256_max_epu32(z,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i))));
        x=_mm256_max_epu32(x,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i+8))));
        y=_mm256_max_epu32(y,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i+16))));
        w=_mm256_max_epu32(w,_mm256_and_si256(abs,_mm256_loadu_si256((const __m256i *)(p+i+24))));
    }
    z=_mm256_max_epu32(_mm256_max_epu32(z,x),_mm256_max_epu32(y,w));
    __m128i v=_mm_max_epu32(_mm256_castsi256_si128(z),_mm256_extracti128_si256(z,1));
    v=_mm_max_epu32(v,_mm_shuffle_epi32(v,0x4e));return (unsigned)_mm_cvtsi128_si32(_mm_max_epu32(v,_mm_shuffle_epi32(v,0xb1)));
}
static inline float as_float(unsigned u){float f;__builtin_memcpy(&f,&u,4);return f;}
static inline float pow2_normal(int e){return as_float((unsigned)(e+127)<<23);}
static __attribute__((noinline)) void scaled_copy(const float *x,float *y,int exponent){
    const int e=exponent>127?127:(exponent < -126?-126:exponent);
    const int rem=exponent-e, f=rem>127?127:(rem < -126?-126:rem);
    __m256 h=_mm256_set1_ps(pow2_normal(e));
    if(!rem){for(int i=0;i<COUNT;i+=8)_mm256_storeu_ps(y+i,_mm256_mul_ps(h,_mm256_loadu_ps(x+i)));return;}
    __m256 l=_mm256_set1_ps(pow2_normal(f)),last=_mm256_set1_ps(pow2_normal(rem-f));
    for(int i=0;i<COUNT;i+=8){__m256 v=_mm256_loadu_ps(x+i);__asm__("vmulps %1,%0,%0" : "+x"(v) : "x"(h));__asm__("vmulps %1,%0,%0" : "+x"(v) : "x"(l));_mm256_storeu_ps(y+i,_mm256_mul_ps(v,last));}
}
static inline int norm_exceeds(const float *c,float threshold){
    __m256 mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)),t=_mm256_set1_ps(threshold);
    for(int i=0;i<COUNT;i+=32){
        __m256 a=_mm256_max_ps(_mm256_and_ps(mask,_mm256_loadu_ps(c+i)),_mm256_and_ps(mask,_mm256_loadu_ps(c+i+8)));
        __m256 b=_mm256_max_ps(_mm256_and_ps(mask,_mm256_loadu_ps(c+i+16)),_mm256_and_ps(mask,_mm256_loadu_ps(c+i+24)));
        if(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_max_ps(a,b),t,_CMP_GT_OQ)))return 1;
    }
    return 0;
}
/* FP32 product residual by FMA and error-free TwoSum. Explicit instructions
   preserve the residual when the caller builds the entire file with fast-math. */
static inline __attribute__((always_inline)) void accurate_step(__m256 a,__m256 b,__m256 *hi,__m256 *lo){
    __m256 p,e,t,b1,err,d,s=*hi,l=*lo;
    __asm__ ("vmulps %[a],%[b],%[p]\n\t" "vmovaps %[p],%[e]\n\t" "vfmsub231ps %[a],%[b],%[e]\n\t"
             "vaddps %[p],%[s],%[t]\n\t" "vsubps %[s],%[t],%[b1]\n\t" "vsubps %[b1],%[t],%[err]\n\t"
             "vsubps %[err],%[s],%[err]\n\t" "vsubps %[b1],%[p],%[d]\n\t" "vaddps %[d],%[err],%[err]\n\t"
             "vaddps %[e],%[err],%[err]\n\t" "vaddps %[err],%[l],%[l]"
             : [p] "=&x"(p),[e] "=&x"(e),[t] "=&x"(t),[b1] "=&x"(b1),[err] "=&x"(err),[d] "=&x"(d),[l] "+&x"(l)
             : [s] "x"(s),[a] "x"(a),[b] "x"(b));
    *hi=t;*lo=l;
}
static __attribute__((noinline)) void accurate_product(const float *a,const float *b,float *c,const int *ids,int nk){
    _Alignas(64) float panel[DIM*16];
    for(int j=0;j<DIM;j+=16){
        for(int k=0;k<nk;++k){_mm256_store_ps(panel+k*16,_mm256_loadu_ps(b+ids[k]*DIM+j));_mm256_store_ps(panel+k*16+8,_mm256_loadu_ps(b+ids[k]*DIM+j+8));}
        for(int i=0;i<DIM;++i){__m256 h0=_mm256_setzero_ps(),l0=h0,h1=h0,l1=h0;
            for(int k=0;k<nk;++k){__m256 x=_mm256_set1_ps(a[i*DIM+ids[k]]);accurate_step(x,_mm256_load_ps(panel+k*16),&h0,&l0);accurate_step(x,_mm256_load_ps(panel+k*16+8),&h1,&l1);}
            _mm256_storeu_ps(c+i*DIM+j,_mm256_add_ps(h0,l0));_mm256_storeu_ps(c+i*DIM+j+8,_mm256_add_ps(h1,l1));
        }
    }
}

/* Repeated TwoSum preserves four successively smaller FP32 components for
   cancellation that would be amplified by a large final exponent restore. */
static inline __attribute__((always_inline)) __m256 two_add(__m256 *acc,__m256 p){
    __m256 t,h,b,e,s=*acc;
    __asm__("vaddps %[p],%[s],%[t]\n\t" "vsubps %[s],%[t],%[b]\n\t" "vsubps %[b],%[t],%[h]\n\t"
            "vsubps %[h],%[s],%[h]\n\t" "vsubps %[b],%[p],%[e]\n\t" "vaddps %[h],%[e],%[e]"
            : [t] "=&x"(t),[h] "=&x"(h),[b] "=&x"(b),[e] "=&x"(e) : [s] "x"(s),[p] "x"(p));*acc=t;return e;
}
static inline __attribute__((always_inline)) void insert_term(__m256 *a,__m256 *b,__m256 *c,__m256 *d,__m256 term){
    term=two_add(a,term);term=two_add(b,term);term=two_add(c,term);*d=_mm256_add_ps(*d,term);
}
static __attribute__((noinline)) void extended_product(const float *a,const float *b,float *c,const int *ids,int nk){
    _Alignas(64) float panel[DIM*8];
    for(int j=0;j<DIM;j+=8){
        for(int k=0;k<nk;++k)_mm256_store_ps(panel+8*k,_mm256_loadu_ps(b+ids[k]*DIM+j));
        for(int i=0;i<DIM;++i){__m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
            for(int k=0;k<nk;++k){__m256 x=_mm256_set1_ps(a[i*DIM+ids[k]]),y=_mm256_load_ps(panel+k*8),p,e;
                __asm__("vmulps %[x],%[y],%[p]\n\t" "vmovaps %[p],%[e]\n\t" "vfmsub231ps %[x],%[y],%[e]"
                        : [p] "=&x"(p),[e] "=&x"(e):[x] "x"(x),[y] "x"(y));
                insert_term(&s0,&s1,&s2,&s3,p);insert_term(&s0,&s1,&s2,&s3,e);
            }
            /* Renormalize from the leading component. Merely adding the tail
               first would lose it when the leading two components cancel. */
            __m256 carry=two_add(&s0,s1);carry=two_add(&s2,carry);s3=_mm256_add_ps(s3,carry);
            carry=two_add(&s0,s2);s3=_mm256_add_ps(s3,carry);
            _mm256_storeu_ps(c+i*DIM+j,_mm256_add_ps(s0,s3));
        }
    }
}
static inline int value_exponent(unsigned u){return u<0x800000u?(31-__builtin_clz(u)-149):((int)(u>>23)-127);}
static inline __m256 mul_stage(__m256 x,__m256 y){__asm__("vmulps %1,%0,%0":"+x"(x):"x"(y));return x;}
/* Determine the true range of matching contraction coordinates before a
   global downscale can discard their products. A zero column or row contributes
   exactly zero; the compensated summation skips it in both operands. */

struct DepthRange {
    _Alignas(64) unsigned am[DIM],bm[DIM];
    int indices[DIM],ne,top;
    unsigned amax,bmax;
};
/* am and bm are exact column and row maxima in the contraction direction.
   Each live coordinate contributes at most 2^top to an absolute dot sum. */
static __attribute__((noinline)) void depth_range(const float *a,const float *b,struct DepthRange *d){
    unsigned *am=d->am,*bm=d->bm;
    __builtin_memset(am,0,sizeof(d->am));
    __m256i mask=_mm256_set1_epi32(0x7fffffff);
    for(int row=0;row<DIM;++row){__m256i maxi=_mm256_setzero_si256();
        for(int j=0;j<DIM;j+=8){
            __m256i va=_mm256_and_si256(mask,_mm256_loadu_si256((const __m256i*)(a+row*DIM+j)));
            __m256i vb=_mm256_and_si256(mask,_mm256_loadu_si256((const __m256i*)(b+row*DIM+j)));
            _mm256_store_si256((__m256i*)(am+j),_mm256_max_epu32(va,_mm256_load_si256((const __m256i*)(am+j))));maxi=_mm256_max_epu32(maxi,vb);
        }
        __m128i m=_mm_max_epu32(_mm256_castsi256_si128(maxi),_mm256_extracti128_si256(maxi,1));m=_mm_max_epu32(m,_mm_shuffle_epi32(m,0x4e));m=_mm_max_epu32(m,_mm_shuffle_epi32(m,0xb1));bm[row]=(unsigned)_mm_cvtsi128_si32(m);
    }
    d->ne=0;d->top=-10000;d->amax=0;d->bmax=0;
    for(int k=0;k<DIM;++k){
        if(am[k]>d->amax)d->amax=am[k]; if(bm[k]>d->bmax)d->bmax=bm[k];
        if(am[k] && bm[k]){
            d->indices[d->ne++]=k;
            int e=value_exponent(am[k])+value_exponent(bm[k])+2;
            if(e>d->top)d->top=e;
        }
    }
}
static __attribute__((noinline)) void recover_known(const float *a,const float *b,float *c,const struct DepthRange *d){
    const unsigned *am=d->am,*bm=d->bm;const int *indices=d->indices;
    int ne=d->ne,top=d->top;
    if(!ne){__builtin_memset(c,0,(size_t)COUNT*sizeof(*c));return;}
    int shift=(top>85 || top < -85)?top:0;
    if(shift){
        _Alignas(64) float alpha[3][DIM],beta[3][DIM];
        for(int k=0;k<DIM;++k){
            if(!am[k]||!bm[k]){for(int z=0;z<3;++z)alpha[z][k]=beta[z][k]=0;continue;}
            int x=(value_exponent(bm[k])-value_exponent(am[k])-shift)/2,y=-shift-x;
            for(int z=0;z<3;++z){int u=x>127?127:x< -126?-126:x,v=y>127?127:y< -126?-126:y;alpha[z][k]=pow2_normal(u);beta[z][k]=pow2_normal(v);x-=u;y-=v;}
        }
        for(int k=0;k<DIM;++k){__m256 y0=_mm256_set1_ps(beta[0][k]),y1=_mm256_set1_ps(beta[1][k]),y2=_mm256_set1_ps(beta[2][k]);
            for(int j=0;j<DIM;j+=8){__m256 x=_mm256_loadu_ps(a+k*DIM+j),y=_mm256_loadu_ps(b+k*DIM+j);
                x=mul_stage(x,_mm256_load_ps(alpha[0]+j));x=mul_stage(x,_mm256_load_ps(alpha[1]+j));x=mul_stage(x,_mm256_load_ps(alpha[2]+j));
                y=mul_stage(y,y0);y=mul_stage(y,y1);y=mul_stage(y,y2);
                _mm256_store_ps(balanced_a+k*DIM+j,x);_mm256_store_ps(balanced_b+k*DIM+j,y);
            }
        }
        a=balanced_a;b=balanced_b;
    }
    accurate_product(a,b,c,indices,ne);
    if(shift>45 && !norm_exceeds(c,0x1p-14f))extended_product(a,b,c,indices,ne);
    if(shift)scaled_copy(c,c,shift);
}
static void recover_original(const float *a,const float *b,float *c){
    struct DepthRange range;depth_range(a,b,&range);recover_known(a,b,c,&range);
}

static void guarded_product(const float *a,const float *b,float *c){
    const float *source_a=a,*source_b=b;
    struct DepthRange range;depth_range(a,b,&range);
    unsigned u=range.amax,v=range.bmax;
    if(u>=0x7f800000u || v>=0x7f800000u){gemm_fallback(a,b,c,DIM,DIM,DIM);return;}
    if(!range.ne){__builtin_memset(c,0,(size_t)COUNT*sizeof(*c));return;}
    int ea=u<0x800000u?(31-__builtin_clz(u)-149):((int)(u>>23)-127);
    int eb=v<0x800000u?(31-__builtin_clz(v)-149):((int)(v>>23)-127),sa=0,sb=0;
    /* Keeping normalized operands near unity also prevents overflow in the
       quadratic row/column correction terms when both inputs are large. */
    unsigned before=_mm_getcsr();int gradual=(ea < -80 || eb < -80 || ea > 80 || eb > 80);
    if(gradual)_mm_setcsr(before & ~0x8040u);
    if(ea < -40 || eb < -40 || ea > 40 || eb > 40){sa=-ea;sb=-eb;}
    else if(ea-eb>1 || eb-ea>1){sa=(eb-ea)/2;sb=-sa;}
    /* With top <= ea+eb-5 every true dot sum falls below half of the
       original cancellation threshold N*2^(ea+eb-4). Reuse the depth
       summary and go straight to the compensated path. */
    if(range.top<=ea+eb-5){
        recover_known(source_a,source_b,c,&range);
        if(gradual)_mm_setcsr((_mm_getcsr()&0x3fu)|(before&~0x3fu));
        return;
    }
    if(sa){scaled_copy(a,balanced_a,sa);a=balanced_a;}
    if(sb){scaled_copy(b,balanced_b,sb);b=balanced_b;}
    float am=pow2_normal(ea+sa+1),bm=pow2_normal(eb+sb+1);
    Scratch256 *inner=&local_inner; Scratch512 *outer=&local_outer;
    __asm__("" : "+r"(inner), "+r"(outer));
    strassen_512(a,b,c,inner,outer);
    /* n*max|A|*max|B| is an upper bound on every absolute dot sum. A small
       output on this scale indicates cancellation or little overlapping support.
       This is a conditioning screen, not a universal forward-error bound. */
    if(!norm_exceeds(c,(am*bm)*(DIM*(1.0f/64.0f))))recover_known(source_a,source_b,c,&range);
    else if(sa+sb)scaled_copy(c,c,-sa-sb);
    if(gradual)_mm_setcsr((_mm_getcsr()&0x3fu)|(before&~0x3fu));
}
static inline unsigned first_range(const float *p){
    __m256i q=_mm256_and_si256(_mm256_loadu_si256((const __m256i*)p),_mm256_set1_epi32(0x7fffffff));
    __m128i v=_mm_max_epu32(_mm256_castsi256_si128(q),_mm256_extracti128_si256(q,1));
    v=_mm_max_epu32(v,_mm_shuffle_epi32(v,0x4e));return (unsigned)_mm_cvtsi128_si32(_mm_max_epu32(v,_mm_shuffle_epi32(v,0xb1)));
}
static void fused_product(const float *a,const float *b,float *c){
    unsigned before=_mm_getcsr(),bounds[2],probe_a=first_range(a),probe_b=first_range(b);
    /* Route extreme scales and trapping environments directly to the original
       preflight. All other inputs receive complete range verification. */
    if((before&0x1f80u)!=0x1f80u || probe_a<0x2b800000u || probe_b<0x2b800000u || probe_a>0x53800000u || probe_b>0x53800000u || (int)(probe_a>>23)-(int)(probe_b>>23)>4 || (int)(probe_b>>23)-(int)(probe_a>>23)>4){guarded_product(a,b,c);return;}
    Scratch256 *inner=&local_inner; Scratch512 *outer=&local_outer;
    __asm__("" : "+r"(inner), "+r"(outer));
    ranged_512(a,b,c,bounds,inner,outer);

    unsigned u=bounds[0],v=bounds[1];

    if(u>=0x00800000u && v>=0x00800000u && u<0x7f800000u && v<0x7f800000u){
        int ea=(int)(u>>23)-127,eb=(int)(v>>23)-127;
        if(ea>=-40 && ea<=40 && eb>=-40 && eb<=40 && ea-eb<=1 && eb-ea<=1){
            if(!norm_exceeds(c,(pow2_normal(ea+1)*pow2_normal(eb+1))*(DIM*(1.0f/64.0f))))recover_original(a,b,c);
            return;
        }
    }
    /* Discard exception flags from a speculative result that needs scaling. */
    _mm_setcsr(before);guarded_product(a,b,c);
}

#endif

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 512) | (N ^ 512) | (K ^ 512)) == 0, 1)) {
        fused_product(A,B,C);
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
