/* Adapted from kosters, AutoPrize entry #134: https://autoprize.org/api/submission?id=134
 * Fuse both 16-column panels in a single traversal of each four-row A block. Unroll the panel transition and pass its initial B vectors directly between the two 4x16 pipelines.
 */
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
#define PANEL(bp,cp,next) \
        "vbroadcastss -128(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0(%[ap]), %%ymm13\n\t"\
        "vmulps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128(%[ap2]), %%ymm14\n\t"\
        "vmulps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0(%[ap2]), %%ymm15\n\t"\
        "vmulps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vmulps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups 128(%[" #bp "]), %%ymm10\n\t"\
        "vmulps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vmulps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups 160(%[" #bp "]), %%ymm11\n\t"\
        "vmulps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vmulps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(1)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(1)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(1)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(1)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups (1+1)*128(%[" #bp "]), %%ymm8\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vmovups (1+1)*128+32(%[" #bp "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(1+1)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(1+1)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(1+1)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(1+1)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups (1+1+1)*128(%[" #bp "]), %%ymm10\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups (1+1+1)*128+32(%[" #bp "]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(3)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(3)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(3)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(3)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups (3+1)*128(%[" #bp "]), %%ymm8\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vmovups (3+1)*128+32(%[" #bp "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(3+1)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(3+1)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(3+1)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(3+1)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups (3+1+1)*128(%[" #bp "]), %%ymm10\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups (3+1+1)*128+32(%[" #bp "]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(5)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(5)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(5)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(5)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups (5+1)*128(%[" #bp "]), %%ymm8\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vmovups (5+1)*128+32(%[" #bp "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(5+1)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(5+1)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(5+1)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(5+1)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups (5+1+1)*128(%[" #bp "]), %%ymm10\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups (5+1+1)*128+32(%[" #bp "]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(7)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(7)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(7)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(7)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups (7+1)*128(%[" #bp "]), %%ymm8\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vmovups (7+1)*128+32(%[" #bp "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(7+1)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(7+1)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(7+1)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(7+1)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups (7+1+1)*128(%[" #bp "]), %%ymm10\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups (7+1+1)*128+32(%[" #bp "]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(9)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(9)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(9)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(9)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups (9+1)*128(%[" #bp "]), %%ymm8\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vmovups (9+1)*128+32(%[" #bp "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(9+1)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(9+1)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(9+1)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(9+1)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups (9+1+1)*128(%[" #bp "]), %%ymm10\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups (9+1+1)*128+32(%[" #bp "]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(11)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(11)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(11)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(11)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups (11+1)*128(%[" #bp "]), %%ymm8\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vmovups (11+1)*128+32(%[" #bp "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(11+1)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(11+1)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(11+1)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(11+1)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups (11+1+1)*128(%[" #bp "]), %%ymm10\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups (11+1+1)*128+32(%[" #bp "]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(13)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(13)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(13)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(13)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups (13+1)*128(%[" #bp "]), %%ymm8\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vmovups (13+1)*128+32(%[" #bp "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(13+1)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(13+1)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(13+1)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(13+1)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups (13+1+1)*128(%[" #bp "]), %%ymm10\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups (13+1+1)*128+32(%[" #bp "]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(15)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(15)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(15)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(15)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups (15+1)*128(%[" #bp "]), %%ymm8\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vmovups (15+1)*128+32(%[" #bp "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(15+1)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(15+1)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(15+1)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(15+1)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups (15+1+1)*128(%[" #bp "]), %%ymm10\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups (15+1+1)*128+32(%[" #bp "]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(17)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(17)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(17)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(17)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups (17+1)*128(%[" #bp "]), %%ymm8\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vmovups (17+1)*128+32(%[" #bp "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(17+1)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(17+1)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(17+1)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(17+1)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups (17+1+1)*128(%[" #bp "]), %%ymm10\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups (17+1+1)*128+32(%[" #bp "]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(19)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(19)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(19)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(19)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups (19+1)*128(%[" #bp "]), %%ymm8\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vmovups (19+1)*128+32(%[" #bp "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(19+1)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(19+1)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(19+1)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(19+1)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups (19+1+1)*128(%[" #bp "]), %%ymm10\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups (19+1+1)*128+32(%[" #bp "]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(21)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(21)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(21)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(21)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups (21+1)*128(%[" #bp "]), %%ymm8\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vmovups (21+1)*128+32(%[" #bp "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(21+1)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(21+1)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(21+1)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(21+1)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups (21+1+1)*128(%[" #bp "]), %%ymm10\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups (21+1+1)*128+32(%[" #bp "]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(23)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(23)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(23)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(23)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups (23+1)*128(%[" #bp "]), %%ymm8\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vmovups (23+1)*128+32(%[" #bp "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(23+1)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(23+1)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(23+1)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(23+1)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups (23+1+1)*128(%[" #bp "]), %%ymm10\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups (23+1+1)*128+32(%[" #bp "]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(25)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(25)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(25)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(25)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups (25+1)*128(%[" #bp "]), %%ymm8\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vmovups (25+1)*128+32(%[" #bp "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(25+1)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(25+1)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(25+1)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(25+1)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups (25+1+1)*128(%[" #bp "]), %%ymm10\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups (25+1+1)*128+32(%[" #bp "]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(27)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(27)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(27)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(27)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups (27+1)*128(%[" #bp "]), %%ymm8\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vmovups (27+1)*128+32(%[" #bp "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(27+1)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(27+1)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(27+1)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(27+1)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups (27+1+1)*128(%[" #bp "]), %%ymm10\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups (27+1+1)*128+32(%[" #bp "]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(29)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(29)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(29)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(29)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups (29+1)*128(%[" #bp "]), %%ymm8\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vmovups (29+1)*128+32(%[" #bp "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+(30)*4(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+(30)*4(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+(30)*4(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+(30)*4(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm3\n\t"\
        "vmovups (30+1)*128(%[" #bp "]), %%ymm10\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vmovups (30+1)*128+32(%[" #bp "]), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm7\n\t"\
        "vbroadcastss -128+124(%[ap]), %%ymm12\n\t"\
        "vbroadcastss    0+124(%[ap]), %%ymm13\n\t"\
        "vfmadd231ps %%ymm10, %%ymm12, %%ymm0\n\t"\
        "vbroadcastss -128+124(%[ap2]), %%ymm14\n\t"\
        "vfmadd231ps %%ymm11, %%ymm12, %%ymm1\n\t"\
        "vbroadcastss    0+124(%[ap2]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm13, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm13, %%ymm3\n\t"\
        "vmovups   0(%[" #next "]), %%ymm8\n\t"\
        "vmovups  32(%[" #next "]), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"\
        "vmovups %%ymm0,   0(%[" #cp "])\n\t"\
        "vmovups %%ymm1,  32(%[" #cp "])\n\t"\
        "vmovups %%ymm2, 128(%[" #cp "])\n\t"\
        "vmovups %%ymm3, 160(%[" #cp "])\n\t"\
        "vmovups %%ymm4, 256(%[" #cp "])\n\t"\
        "vmovups %%ymm5, 288(%[" #cp "])\n\t"\
        "vmovups %%ymm6, 384(%[" #cp "])\n\t"\
        "vmovups %%ymm7, 416(%[" #cp "])\n\t"
        const float *ap=A+32,*ap2=A+96,*b0=B,*b1=B+16;
        float *c0=C,*c1=C+16;
        long groups=8;
        __asm__ volatile(
            "vmovups   0(%[b0]), %%ymm8\n\t"
            "vmovups  32(%[b0]), %%ymm9\n\t"
            ".p2align 5\n1:\n\t"
            PANEL(b0,c0,b1)
            PANEL(b1,c1,b0)
            "addq $512, %[ap]\n\t" "addq $512, %[ap2]\n\t"
            "addq $512, %[c0]\n\t" "addq $512, %[c1]\n\t"
            "decq %[groups]\n\t" "jnz 1b\n\t"
            : [ap] "+&r"(ap), [ap2] "+&r"(ap2), [c0] "+&r"(c0), [c1] "+&r"(c1), [groups] "+&r"(groups)
            : [b0] "r"(b0), [b1] "r"(b1)
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc","memory");
        #undef PANEL
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
