/* Forms outer SUM/DIFFERENCE tiles directly in the four-row stripe representation consumed by the microkernel. */
/* Adapted from tcb_dna, AutoPrize entry 456: https://autoprize.org/api/submission?id=456
   Streams each rank product across 16-column right panels while outer transforms are created directly in the leaf layouts. */
/* Adapted from kosters, AutoPrize entry 472: https://autoprize.org/api/submission?id=472
   Forms parent transforms directly in the leaf kernel’s native data order; unmodified outer quadrants are read directly. */
/* Adapted from rpinho, AutoPrize entry 451: https://autoprize.org/api/submission?id=451
   Keeps leaf operands and their Winograd corrections in kernel-native order through both levels of the recursion. */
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

static __attribute__((noinline)) void add_stripes(const float *x,int lx,const float *y,int ly,float *out,float *xi){
    for(int i=0;i<128;i+=4){
        __m256 acc=_mm256_setzero_ps();
        for(int k=0;k<128;k+=8){
            __m256 v0=_mm256_add_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+0*8+(k%8)),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+0*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+0*8+(k%8),v0);
            __m256 v1=_mm256_add_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+1*8+(k%8)),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+1*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+1*8+(k%8),v1);
            __m256 v2=_mm256_add_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+2*8+(k%8)),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+2*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+2*8+(k%8),v2);
            __m256 v3=_mm256_add_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+3*8+(k%8)),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+3*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+3*8+(k%8),v3);
            __m256 t01=_mm256_shuffle_ps(v0,v1,0xee),t23=_mm256_shuffle_ps(v2,v3,0xee);
            acc=_mm256_fmadd_ps(_mm256_shuffle_ps(t01,t23,0x88),_mm256_shuffle_ps(t01,t23,0xdd),acc);
        }
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1)));
    }
}
static __attribute__((noinline)) void sub_stripes(const float *x,int lx,const float *y,int ly,float *out,float *xi){
    for(int i=0;i<128;i+=4){
        __m256 acc=_mm256_setzero_ps();
        for(int k=0;k<128;k+=8){
            __m256 v0=_mm256_sub_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+0*8+(k%8)),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+0*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+0*8+(k%8),v0);
            __m256 v1=_mm256_sub_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+1*8+(k%8)),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+1*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+1*8+(k%8),v1);
            __m256 v2=_mm256_sub_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+2*8+(k%8)),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+2*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+2*8+(k%8),v2);
            __m256 v3=_mm256_sub_ps(_mm256_loadu_ps(x+(i/4)*512+(k/8)*32+3*8+(k%8)),_mm256_loadu_ps(y+(i/4)*512+(k/8)*32+3*8+(k%8)));
            _mm256_store_ps(out+(i/4)*512+(k/8)*32+3*8+(k%8),v3);
            __m256 t01=_mm256_shuffle_ps(v0,v1,0xee),t23=_mm256_shuffle_ps(v2,v3,0xee);
            acc=_mm256_fmadd_ps(_mm256_shuffle_ps(t01,t23,0x88),_mm256_shuffle_ps(t01,t23,0xdd),acc);
        }
        _mm_store_ps(xi+i,_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1)));
    }
}
typedef struct {float d[8*BP_STRIDE], corr[128];} right_tile;
static _Alignas(64) struct {right_tile tmp[4],p,q;} right_ws;
static __attribute__((noinline)) void delta_panel(const float *x,const float *y,float *d,float *corr){
    __m256 s0=_mm256_setzero_ps(),s1=s0;
    for(int k=0;k<128;k+=4){
        int t=k*16;
        __m256 z0=_mm256_load_ps(x+t+0)-_mm256_load_ps(y+t+0);_mm256_store_ps(d+t+0,z0);
        __m256 z8=_mm256_load_ps(x+t+8)-_mm256_load_ps(y+t+8);_mm256_store_ps(d+t+8,z8);
        __m256 z16=_mm256_load_ps(x+t+16)-_mm256_load_ps(y+t+16);_mm256_store_ps(d+t+16,z16);
        __m256 z24=_mm256_load_ps(x+t+24)-_mm256_load_ps(y+t+24);_mm256_store_ps(d+t+24,z24);
        __m256 z32=_mm256_load_ps(x+t+32)-_mm256_load_ps(y+t+32);_mm256_store_ps(d+t+32,z32);
        __m256 z40=_mm256_load_ps(x+t+40)-_mm256_load_ps(y+t+40);_mm256_store_ps(d+t+40,z40);
        __m256 z48=_mm256_load_ps(x+t+48)-_mm256_load_ps(y+t+48);_mm256_store_ps(d+t+48,z48);
        __m256 z56=_mm256_load_ps(x+t+56)-_mm256_load_ps(y+t+56);_mm256_store_ps(d+t+56,z56);
        s0=_mm256_fnmadd_ps(z32,z48,s0);s1=_mm256_fnmadd_ps(z40,z56,s1);
    }
    _mm256_store_ps(corr,s0);_mm256_store_ps(corr+8,s1);
}

typedef struct {float d[128*128],corr[128],pad[16];} left_tile;
static _Alignas(64) struct {left_tile tmp[4],p;} left_ws;
static __attribute__((noinline)) void make_left(const float *a,int ld,left_tile *o){copy_A_128_xissp(a,ld,o->d,o->corr);}
static __attribute__((noinline)) void add_left(const left_tile *x,const left_tile *y,left_tile *o){add_stripes(x->d,128,y->d,128,o->d,o->corr);}
static __attribute__((noinline)) void sub_left(const left_tile *x,const left_tile *y,left_tile *o){sub_stripes(x->d,128,y->d,128,o->d,o->corr);}
static __attribute__((noinline)) void child_00(
    const float * restrict A, int lda, const float * restrict B, int ldb, float * restrict C, int ldc)
{
    const float *A11 = A, *A12 = A + 128, *A21 = A + (size_t)128 * lda, *A22 = A21 + 128;
    const float *B11 = B, *B12 = B + 128, *B21 = B + (size_t)128 * ldb, *B22 = B21 + 128;
    float *C11 = C, *C12 = C + 128, *C21 = C + (size_t)128 * ldc, *C22 = C21 + 128;

    sub_A_128_xissp(A11, lda, A21, lda, ws.Xb1, ws.xi);
    for(int j=0;j<8;++j){
        sub_pack_panel_ssp(B22+j*16,ldb,B12+j*16,ldb,ws.Bp128,ws.neg_eta);
        run_panel_store(ws.Xb1,ws.Bp128,C21+j*16,ldc,ws.xi,ws.neg_eta);
    }

    add_A_128_xissp(A21, lda, A22, lda, ws.Xb1, ws.xi);
    for(int j=0;j<8;++j){
        sub_pack_panel_ssp(B12+j*16,ldb,B11+j*16,ldb,ws.Yb1+j*BP_STRIDE,ws.neg_eta);
        run_panel_store(ws.Xb1,ws.Yb1+j*BP_STRIDE,C22+j*16,ldc,ws.xi,ws.neg_eta);
    }

    sub_X_128(ws.Xb1, 128, A11, lda, ws.Xb1, ws.xi);
    for(int j=0;j<8;++j){
        sub_row_minus_packed_ssp(B22+j*16,ldb,ws.Yb1+j*BP_STRIDE,ws.neg_eta);
        run_panel_store(ws.Xb1,ws.Yb1+j*BP_STRIDE,C12+j*16,ldc,ws.xi,ws.neg_eta);
    }

    sub_Y_128(A12, lda, ws.Xb1, 128, ws.Xb1, ws.xi);
    for(int j=0;j<8;++j){
        pack_panel_ssp(B22+j*16,ldb,ws.Bp128,ws.neg_eta);
        run_panel_store(ws.Xb1,ws.Bp128,C11+j*16,ldc,ws.xi,ws.neg_eta);
    }

    copy_A_128_xissp(A11, lda, ws.Acopy, ws.xi);
    for(int j=0;j<8;++j){
        pack_panel_ssp(B11+j*16,ldb,ws.Bp128,ws.neg_eta);
        run_panel_store(ws.Acopy,ws.Bp128,ws.Xb1+j*16,128,ws.xi,ws.neg_eta);
    }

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

    copy_A_128_xissp(A22, lda, ws.Acopy, ws.xi);
    for(int j=0;j<8;++j){
        sub_packed_minus_row_ssp(ws.Yb1+j*BP_STRIDE,B21+j*16,ldb,ws.neg_eta);
        run_panel_sub(ws.Acopy,ws.Yb1+j*BP_STRIDE,C21+j*16,ldc,ws.xi,ws.neg_eta);
    }

    copy_A_128_xissp(A12, lda, ws.Acopy, ws.xi);
    for(int j=0;j<8;++j){
        pack_panel_ssp(B21+j*16,ldb,ws.Bp128,ws.neg_eta);
        run_panel_addx(ws.Acopy,ws.Bp128,C11+j*16,ldc,ws.xi,ws.neg_eta,ws.Xb1+j*16);
    }
}

static __attribute__((noinline)) void child_01(
    const float * restrict A, int lda, const right_tile *B, float * restrict C, int ldc)
{
    const float *A11 = A, *A12 = A + 128, *A21 = A + (size_t)128 * lda, *A22 = A21 + 128;

    float *C11 = C, *C12 = C + 128, *C21 = C + (size_t)128 * ldc, *C22 = C21 + 128;

    sub_A_128_xissp(A11, lda, A21, lda, ws.Xb1, ws.xi);
    for(int j=0;j<8;++j){
        delta_panel((B+3)->d+j*BP_STRIDE,(B+1)->d+j*BP_STRIDE,ws.Bp128,ws.neg_eta);
        run_panel_store(ws.Xb1,ws.Bp128,C21+j*16,ldc,ws.xi,ws.neg_eta);
    }

    add_A_128_xissp(A21, lda, A22, lda, ws.Xb1, ws.xi);
    for(int j=0;j<8;++j){
        delta_panel((B+1)->d+j*BP_STRIDE,(B)->d+j*BP_STRIDE,(&right_ws.p)->d+j*BP_STRIDE,ws.neg_eta);
        run_panel_store(ws.Xb1,right_ws.p.d+j*BP_STRIDE,C22+j*16,ldc,ws.xi,ws.neg_eta);
    }

    sub_X_128(ws.Xb1, 128, A11, lda, ws.Xb1, ws.xi);
    for(int j=0;j<8;++j){
        delta_panel((B+3)->d+j*BP_STRIDE,(&right_ws.p)->d+j*BP_STRIDE,(&right_ws.p)->d+j*BP_STRIDE,ws.neg_eta);
        run_panel_store(ws.Xb1,right_ws.p.d+j*BP_STRIDE,C12+j*16,ldc,ws.xi,ws.neg_eta);
    }

    sub_Y_128(A12, lda, ws.Xb1, 128, ws.Xb1, ws.xi);
    for(int j=0;j<8;++j){
        
        run_panel_store(ws.Xb1,B[3].d+j*BP_STRIDE,C11+j*16,ldc,ws.xi,B[3].corr+j*16);
    }

    copy_A_128_xissp(A11, lda, ws.Acopy, ws.xi);
    for(int j=0;j<8;++j){
        
        run_panel_store(ws.Acopy,B[0].d+j*BP_STRIDE,ws.Xb1+j*16,128,ws.xi,B[0].corr+j*16);
    }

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

    copy_A_128_xissp(A22, lda, ws.Acopy, ws.xi);
    for(int j=0;j<8;++j){
        delta_panel((&right_ws.p)->d+j*BP_STRIDE,(B+2)->d+j*BP_STRIDE,(&right_ws.p)->d+j*BP_STRIDE,ws.neg_eta);
        run_panel_sub(ws.Acopy,right_ws.p.d+j*BP_STRIDE,C21+j*16,ldc,ws.xi,ws.neg_eta);
    }

    copy_A_128_xissp(A12, lda, ws.Acopy, ws.xi);
    for(int j=0;j<8;++j){
        
        run_panel_addx(ws.Acopy,B[2].d+j*BP_STRIDE,C11+j*16,ldc,ws.xi,B[2].corr+j*16,ws.Xb1+j*16);
    }
}

static __attribute__((noinline)) void child_10(
    const left_tile *A, const float * restrict B, int ldb, float * restrict C, int ldc)
{

    const float *B11 = B, *B12 = B + 128, *B21 = B + (size_t)128 * ldb, *B22 = B21 + 128;
    float *C11 = C, *C12 = C + 128, *C21 = C + (size_t)128 * ldc, *C22 = C21 + 128;

    sub_left(A,A+2,&left_ws.p);
    for(int j=0;j<8;++j){
        sub_pack_panel_ssp(B22+j*16,ldb,B12+j*16,ldb,ws.Bp128,ws.neg_eta);
        run_panel_store(left_ws.p.d,ws.Bp128,C21+j*16,ldc,left_ws.p.corr,ws.neg_eta);
    }

    add_left(A+2,A+3,&left_ws.p);
    for(int j=0;j<8;++j){
        sub_pack_panel_ssp(B12+j*16,ldb,B11+j*16,ldb,ws.Yb1+j*BP_STRIDE,ws.neg_eta);
        run_panel_store(left_ws.p.d,ws.Yb1+j*BP_STRIDE,C22+j*16,ldc,left_ws.p.corr,ws.neg_eta);
    }

    sub_left(&left_ws.p,A,&left_ws.p);
    for(int j=0;j<8;++j){
        sub_row_minus_packed_ssp(B22+j*16,ldb,ws.Yb1+j*BP_STRIDE,ws.neg_eta);
        run_panel_store(left_ws.p.d,ws.Yb1+j*BP_STRIDE,C12+j*16,ldc,left_ws.p.corr,ws.neg_eta);
    }

    sub_left(A+1,&left_ws.p,&left_ws.p);
    for(int j=0;j<8;++j){
        pack_panel_ssp(B22+j*16,ldb,ws.Bp128,ws.neg_eta);
        run_panel_store(left_ws.p.d,ws.Bp128,C11+j*16,ldc,left_ws.p.corr,ws.neg_eta);
    }


    for(int j=0;j<8;++j){
        pack_panel_ssp(B11+j*16,ldb,ws.Bp128,ws.neg_eta);
        run_panel_store(A[0].d,ws.Bp128,ws.Xb1+j*16,128,A[0].corr,ws.neg_eta);
    }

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


    for(int j=0;j<8;++j){
        sub_packed_minus_row_ssp(ws.Yb1+j*BP_STRIDE,B21+j*16,ldb,ws.neg_eta);
        run_panel_sub(A[3].d,ws.Yb1+j*BP_STRIDE,C21+j*16,ldc,A[3].corr,ws.neg_eta);
    }


    for(int j=0;j<8;++j){
        pack_panel_ssp(B21+j*16,ldb,ws.Bp128,ws.neg_eta);
        run_panel_addx(A[1].d,ws.Bp128,C11+j*16,ldc,A[1].corr,ws.neg_eta,ws.Xb1+j*16);
    }
}

static __attribute__((noinline)) void child_11(
    const left_tile *A, const right_tile *B, float * restrict C, int ldc)
{


    float *C11 = C, *C12 = C + 128, *C21 = C + (size_t)128 * ldc, *C22 = C21 + 128;

    sub_left(A,A+2,&left_ws.p);
    for(int j=0;j<8;++j){
        delta_panel((B+3)->d+j*BP_STRIDE,(B+1)->d+j*BP_STRIDE,ws.Bp128,ws.neg_eta);
        run_panel_store(left_ws.p.d,ws.Bp128,C21+j*16,ldc,left_ws.p.corr,ws.neg_eta);
    }

    add_left(A+2,A+3,&left_ws.p);
    for(int j=0;j<8;++j){
        delta_panel((B+1)->d+j*BP_STRIDE,(B)->d+j*BP_STRIDE,(&right_ws.p)->d+j*BP_STRIDE,ws.neg_eta);
        run_panel_store(left_ws.p.d,right_ws.p.d+j*BP_STRIDE,C22+j*16,ldc,left_ws.p.corr,ws.neg_eta);
    }

    sub_left(&left_ws.p,A,&left_ws.p);
    for(int j=0;j<8;++j){
        delta_panel((B+3)->d+j*BP_STRIDE,(&right_ws.p)->d+j*BP_STRIDE,(&right_ws.p)->d+j*BP_STRIDE,ws.neg_eta);
        run_panel_store(left_ws.p.d,right_ws.p.d+j*BP_STRIDE,C12+j*16,ldc,left_ws.p.corr,ws.neg_eta);
    }

    sub_left(A+1,&left_ws.p,&left_ws.p);
    for(int j=0;j<8;++j){
        
        run_panel_store(left_ws.p.d,B[3].d+j*BP_STRIDE,C11+j*16,ldc,left_ws.p.corr,B[3].corr+j*16);
    }


    for(int j=0;j<8;++j){
        
        run_panel_store(A[0].d,B[0].d+j*BP_STRIDE,ws.Xb1+j*16,128,A[0].corr,B[0].corr+j*16);
    }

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


    for(int j=0;j<8;++j){
        delta_panel((&right_ws.p)->d+j*BP_STRIDE,(B+2)->d+j*BP_STRIDE,(&right_ws.p)->d+j*BP_STRIDE,ws.neg_eta);
        run_panel_sub(A[3].d,right_ws.p.d+j*BP_STRIDE,C21+j*16,ldc,A[3].corr,ws.neg_eta);
    }


    for(int j=0;j<8;++j){
        
        run_panel_addx(A[1].d,B[2].d+j*BP_STRIDE,C11+j*16,ldc,A[1].corr,B[2].corr+j*16,ws.Xb1+j*16);
    }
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
        }
    }

    for(int q=0;q<4;++q) sub_A_128_xissp(A11+(q/2)*128*512+(q%2)*128,512,A21+(q/2)*128*512+(q%2)*128,512,left_ws.tmp[q].d,left_ws.tmp[q].corr);
    for(int q=0;q<4;++q)for(int jb=0;jb<8;++jb) sub_pack_panel_ssp(B22+(q/2)*128*512+(q%2)*128+jb*16,512,B12+(q/2)*128*512+(q%2)*128+jb*16,512,right_ws.tmp[q].d+jb*BP_STRIDE,right_ws.tmp[q].corr+jb*16);
    child_11(left_ws.tmp, right_ws.tmp, C21, ldc);

    for (int i = 0; i < 256; ++i) {
        const float *a21 = A21 + i * 512, *a22 = A22 + i * 512;
        const float *b12 = B12 + i * 512, *b11 = B11 + i * 512;
        float *xb = ws.Xb0 + i * 256, *yb = ws.Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
        }
    }

    for(int q=0;q<4;++q) add_A_128_xissp(A21+(q/2)*128*512+(q%2)*128,512,A22+(q/2)*128*512+(q%2)*128,512,left_ws.tmp[q].d,left_ws.tmp[q].corr);
    for(int q=0;q<4;++q)for(int jb=0;jb<8;++jb) sub_pack_panel_ssp(B12+(q/2)*128*512+(q%2)*128+jb*16,512,B11+(q/2)*128*512+(q%2)*128+jb*16,512,right_ws.tmp[q].d+jb*BP_STRIDE,right_ws.tmp[q].corr+jb*16);
    child_11(left_ws.tmp, right_ws.tmp, C22, ldc);

    for (int i = 0; i < 256; ++i) {
        const float *a11 = A11 + i * 512, *b22 = B22 + i * 512;
        float *xb = ws.Xb0 + i * 256, *yb = ws.Yb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
        }
    }

    for(int q=0;q<4;++q) sub_X_128(left_ws.tmp[q].d,128,A11+(q/2)*128*512+(q%2)*128,512,left_ws.tmp[q].d,left_ws.tmp[q].corr);
    for(int q=0;q<4;++q)for(int jb=0;jb<8;++jb) sub_row_minus_packed_ssp(B22+(q/2)*128*512+(q%2)*128+jb*16,512,right_ws.tmp[q].d+jb*BP_STRIDE,right_ws.tmp[q].corr+jb*16);
    child_11(left_ws.tmp, right_ws.tmp, C12, ldc);

    for (int i = 0; i < 256; ++i) {
        const float *a12 = A12 + i * 512;
        float *xb = ws.Xb0 + i * 256;
        for (int j = 0; j < 256; j += 16) {
        }
    }

    for(int q=0;q<4;++q) sub_Y_128(A12+(q/2)*128*512+(q%2)*128,512,left_ws.tmp[q].d,128,left_ws.tmp[q].d,left_ws.tmp[q].corr);
    child_10(left_ws.tmp, B22, ldb, C11, ldc);


    child_00(A11, lda, B11, ldb, ws.Xb0, 256);

    for (int i = 0; i < 256; ++i) {
        const float *x = ws.Xb0 + (size_t)i * 256;
        const float *bs = B21 + (size_t)i * 512;
        float *t4 = ws.Yb0 + (size_t)i * 256;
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


    for(int q=0;q<4;++q)for(int jb=0;jb<8;++jb) sub_packed_minus_row_ssp(right_ws.tmp[q].d+jb*BP_STRIDE,B21+(q/2)*128*512+(q%2)*128+jb*16,512,right_ws.tmp[q].corr+jb*16);
    child_01(A22, lda, right_ws.tmp, C11, ldc);

    child_00(A12, lda, B21, ldb, ws.Yb0, 256);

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
