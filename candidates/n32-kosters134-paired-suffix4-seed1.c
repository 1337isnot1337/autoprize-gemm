/* Extends kosters' AutoPrize #134, https://autoprize.org/api/submission?id=134 .
   Keep the two-bank direct pipeline for the first 24 levels. For the remaining
   8 levels compute a paired inner product and amortize its corrections across tiles. */
#include <stddef.h>
#include <immintrin.h>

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

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 32) | (N ^ 32) | (K ^ 32)) == 0, 1)) {
        /* 1-copy 4x16 double-buffered B, disp8 ap/ap2, FULL K=32 unrolled (0 k-branches!) */
        #define P4_32(k, b0, b1, bn0, bn1) \
            "vbroadcastss -128+(" #k ")*4(%[ap]), %%ymm12\n\t" \
            "vbroadcastss    0+(" #k ")*4(%[ap]), %%ymm13\n\t" \
            "vfmadd231ps " b0 ", %%ymm12, %%ymm0\n\t" \
            "vbroadcastss -128+(" #k ")*4(%[ap2]), %%ymm14\n\t" \
            "vfmadd231ps " b1 ", %%ymm12, %%ymm1\n\t" \
            "vbroadcastss    0+(" #k ")*4(%[ap2]), %%ymm15\n\t" \
            "vfmadd231ps " b0 ", %%ymm13, %%ymm2\n\t" \
            "vfmadd231ps " b1 ", %%ymm13, %%ymm3\n\t" \
            "vmovups (" #k "+1)*128(%[bp]), " bn0 "\n\t" \
            "vfmadd231ps " b0 ", %%ymm14, %%ymm4\n\t" \
            "vfmadd231ps " b1 ", %%ymm14, %%ymm5\n\t" \
            "vmovups (" #k "+1)*128+32(%[bp]), " bn1 "\n\t" \
            "vfmadd231ps " b0 ", %%ymm15, %%ymm6\n\t" \
            "vfmadd231ps " b1 ", %%ymm15, %%ymm7\n\t"


        _Alignas(64) float row[32], negcol[32];
        for(int i=0;i<32;i++){
            float s=0;
            for(int k=24;k<32;k+=2) s+=A[i*32+k]*A[i*32+k+1];
            row[i]=s;
        }
        for(int j=0;j<32;j+=8){
            __m256 e=_mm256_setzero_ps();
            for(int k=24;k<32;k+=2) e=_mm256_fnmadd_ps(_mm256_loadu_ps(B+k*32+j),_mm256_loadu_ps(B+(k+1)*32+j),e);
            _mm256_store_ps(negcol+j,e);
        }
        for(int j=0;j<32;j+=16) for(int i=0;i<32;i+=4){
            __asm__ volatile(
            "vmovups (%[col]), %%ymm8\n\t"
            "vmovups 32(%[col]), %%ymm9\n\t"
            "vbroadcastss 0(%[row]), %%ymm12\n\t"
            "vsubps %%ymm12, %%ymm8, %%ymm0\n\t"
            "vsubps %%ymm12, %%ymm9, %%ymm1\n\t"
            "vbroadcastss 4(%[row]), %%ymm12\n\t"
            "vsubps %%ymm12, %%ymm8, %%ymm2\n\t"
            "vsubps %%ymm12, %%ymm9, %%ymm3\n\t"
            "vbroadcastss 8(%[row]), %%ymm12\n\t"
            "vsubps %%ymm12, %%ymm8, %%ymm4\n\t"
            "vsubps %%ymm12, %%ymm9, %%ymm5\n\t"
            "vbroadcastss 12(%[row]), %%ymm12\n\t"
            "vsubps %%ymm12, %%ymm8, %%ymm6\n\t"
            "vsubps %%ymm12, %%ymm9, %%ymm7\n\t"
            "vmovups   0(%[bp]), %%ymm8\n\t"
            "vmovups  32(%[bp]), %%ymm9\n\t"
            "vbroadcastss -128(%[ap]), %%ymm12\n\t"
            "vbroadcastss    0(%[ap]), %%ymm13\n\t"
            "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"
            "vbroadcastss -128(%[ap2]), %%ymm14\n\t"
            "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"
            "vbroadcastss    0(%[ap2]), %%ymm15\n\t"
            "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"
            "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"
            "vmovups 128(%[bp]), %%ymm10\n\t"
            "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
            "vmovups 160(%[bp]), %%ymm11\n\t"
            "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"
            "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"

            P4_32(1, "%%ymm10", "%%ymm11", "%%ymm8", "%%ymm9")
            P4_32(2, "%%ymm8", "%%ymm9", "%%ymm10", "%%ymm11")
            P4_32(3, "%%ymm10", "%%ymm11", "%%ymm8", "%%ymm9")
            P4_32(4, "%%ymm8", "%%ymm9", "%%ymm10", "%%ymm11")
            P4_32(5, "%%ymm10", "%%ymm11", "%%ymm8", "%%ymm9")
            P4_32(6, "%%ymm8", "%%ymm9", "%%ymm10", "%%ymm11")
            P4_32(7, "%%ymm10", "%%ymm11", "%%ymm8", "%%ymm9")
            P4_32(8, "%%ymm8", "%%ymm9", "%%ymm10", "%%ymm11")
            P4_32(9, "%%ymm10", "%%ymm11", "%%ymm8", "%%ymm9")
            P4_32(10, "%%ymm8", "%%ymm9", "%%ymm10", "%%ymm11")
            P4_32(11, "%%ymm10", "%%ymm11", "%%ymm8", "%%ymm9")
            P4_32(12, "%%ymm8", "%%ymm9", "%%ymm10", "%%ymm11")
            P4_32(13, "%%ymm10", "%%ymm11", "%%ymm8", "%%ymm9")
            P4_32(14, "%%ymm8", "%%ymm9", "%%ymm10", "%%ymm11")
            P4_32(15, "%%ymm10", "%%ymm11", "%%ymm8", "%%ymm9")
            P4_32(16, "%%ymm8", "%%ymm9", "%%ymm10", "%%ymm11")
            P4_32(17, "%%ymm10", "%%ymm11", "%%ymm8", "%%ymm9")
            P4_32(18, "%%ymm8", "%%ymm9", "%%ymm10", "%%ymm11")
            P4_32(19, "%%ymm10", "%%ymm11", "%%ymm8", "%%ymm9")
            P4_32(20, "%%ymm8", "%%ymm9", "%%ymm10", "%%ymm11")
            P4_32(21, "%%ymm10", "%%ymm11", "%%ymm8", "%%ymm9")
            P4_32(22, "%%ymm8", "%%ymm9", "%%ymm10", "%%ymm11")
            P4_32(23, "%%ymm10", "%%ymm11", "%%ymm8", "%%ymm9")
            "vmovups 3200(%[bp]), %%ymm10\n\t"
            "vmovups 3232(%[bp]), %%ymm11\n\t"
            "vbroadcastss -32(%[ap]), %%ymm12\n\t"
            "vbroadcastss -28(%[ap]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm0\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm1\n\t"
            "vbroadcastss 96(%[ap]), %%ymm12\n\t"
            "vbroadcastss 100(%[ap]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -32(%[ap2]), %%ymm12\n\t"
            "vbroadcastss -28(%[ap2]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm5\n\t"
            "vbroadcastss 96(%[ap2]), %%ymm12\n\t"
            "vbroadcastss 100(%[ap2]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm7\n\t"
            "vmovups 3328(%[bp]), %%ymm8\n\t"
            "vmovups 3456(%[bp]), %%ymm10\n\t"
            "vmovups 3360(%[bp]), %%ymm9\n\t"
            "vmovups 3488(%[bp]), %%ymm11\n\t"
            "vbroadcastss -24(%[ap]), %%ymm12\n\t"
            "vbroadcastss -20(%[ap]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm0\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm1\n\t"
            "vbroadcastss 104(%[ap]), %%ymm12\n\t"
            "vbroadcastss 108(%[ap]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -24(%[ap2]), %%ymm12\n\t"
            "vbroadcastss -20(%[ap2]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm5\n\t"
            "vbroadcastss 104(%[ap2]), %%ymm12\n\t"
            "vbroadcastss 108(%[ap2]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm7\n\t"
            "vmovups 3584(%[bp]), %%ymm8\n\t"
            "vmovups 3712(%[bp]), %%ymm10\n\t"
            "vmovups 3616(%[bp]), %%ymm9\n\t"
            "vmovups 3744(%[bp]), %%ymm11\n\t"
            "vbroadcastss -16(%[ap]), %%ymm12\n\t"
            "vbroadcastss -12(%[ap]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm0\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm1\n\t"
            "vbroadcastss 112(%[ap]), %%ymm12\n\t"
            "vbroadcastss 116(%[ap]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -16(%[ap2]), %%ymm12\n\t"
            "vbroadcastss -12(%[ap2]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm5\n\t"
            "vbroadcastss 112(%[ap2]), %%ymm12\n\t"
            "vbroadcastss 116(%[ap2]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm7\n\t"
            "vmovups 3840(%[bp]), %%ymm8\n\t"
            "vmovups 3968(%[bp]), %%ymm10\n\t"
            "vmovups 3872(%[bp]), %%ymm9\n\t"
            "vmovups 4000(%[bp]), %%ymm11\n\t"
            "vbroadcastss -8(%[ap]), %%ymm12\n\t"
            "vbroadcastss -4(%[ap]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm0\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm1\n\t"
            "vbroadcastss 120(%[ap]), %%ymm12\n\t"
            "vbroadcastss 124(%[ap]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm2\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm3\n\t"
            "vbroadcastss -8(%[ap2]), %%ymm12\n\t"
            "vbroadcastss -4(%[ap2]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm4\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm5\n\t"
            "vbroadcastss 120(%[ap2]), %%ymm12\n\t"
            "vbroadcastss 124(%[ap2]), %%ymm13\n\t"
            "vaddps %%ymm10, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm8, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm6\n\t"
            "vaddps %%ymm11, %%ymm12, %%ymm14\n\t"
            "vaddps %%ymm9, %%ymm13, %%ymm15\n\t"
            "vfmadd231ps %%ymm14, %%ymm15, %%ymm7\n\t"
            "vmovups %%ymm0, 0(%[cp])\n\t"
            "vmovups %%ymm1, 32(%[cp])\n\t"
            "vmovups %%ymm2, 128(%[cp])\n\t"
            "vmovups %%ymm3, 160(%[cp])\n\t"
            "vmovups %%ymm4, 256(%[cp])\n\t"
            "vmovups %%ymm5, 288(%[cp])\n\t"
            "vmovups %%ymm6, 384(%[cp])\n\t"
            "vmovups %%ymm7, 416(%[cp])\n\t"
                : : [ap] "r"(A+i*32+32), [ap2] "r"(A+i*32+96), [bp] "r"(B+j), [cp] "r"(C+i*32+j),
                    [row] "r"(row+i), [col] "r"(negcol+j)
                : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory");
        }
        #undef P4_32
        return;
    }
#endif
    gemm_fallback(A,B,C,M,N,K);
}
