/* Davis #410, derived from rpinho #381: https://autoprize.org/api/submission?id=410 and https://autoprize.org/api/submission?id=381.
 * Advance the taller row pipeline in short depth groups. A single 128-byte GPR index reaches all A rows and each B vector within its group with signed-byte displacements. */
#include <immintrin.h>
#include <stddef.h>

static __attribute__((cold,noinline)) void rectangular(const float *a, const float *b, float *c,
                                                       int m, int n, int k) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float s = 0;
            for (int p = 0; p < k; ++p) s += a[(size_t)i*k+p] * b[(size_t)p*n+j];
            c[(size_t)i*n+j] = s;
        }
    }
}
#define KSTEP5 \
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -64(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups 0(%[bp],%[stride],1), %%ymm10\n\t"\
        "vmovups 32(%[bp],%[stride],1), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 64(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss -64(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 68(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -60(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -60(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups 0(%[bp],%[stride],2), %%ymm8\n\t"\
        "vmovups 32(%[bp],%[stride],2), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 68(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss -60(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 72(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -56(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -56(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups -128(%[bp],%[stride],4), %%ymm10\n\t"\
        "vmovups -96(%[bp],%[stride],4), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 72(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss -56(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 76(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -52(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -52(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups 0(%[bp],%[stride],4), %%ymm8\n\t"\
        "vmovups 32(%[bp],%[stride],4), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 76(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss -52(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 80(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -48(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -48(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups 0(%[bh],%[stride],1), %%ymm10\n\t"\
        "vmovups 32(%[bh],%[stride],1), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 80(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss -48(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 84(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -44(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -44(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups 0(%[bh],%[stride],2), %%ymm8\n\t"\
        "vmovups 32(%[bh],%[stride],2), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 84(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss -44(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 88(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -40(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -40(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups -128(%[bh],%[stride],4), %%ymm10\n\t"\
        "vmovups -96(%[bh],%[stride],4), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 88(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss -40(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 92(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -36(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -36(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups 0(%[bh],%[stride],4), %%ymm8\n\t"\
        "vmovups 32(%[bh],%[stride],4), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 92(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss -36(%[ap],%[stride],4), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm12\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm13\n\t"\
        "vbroadcastss 96(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -32(%[ap]), %%ymm15\n\t"\
        "add $32, %[ap]\n\t"\
        "add $1024, %[bp]\n\t"\
        "add $1024, %[bh]\n\t"
static __attribute__((always_inline)) inline void tile5(const float *a,const float *b,float*c) {
    size_t ap=(size_t)a+64,bp=(size_t)b,cp=(size_t)c+64;
    size_t bh=bp+512;
    unsigned count=3;
    __asm__ volatile(
        "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
        "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
        "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
        "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
        "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
        "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
        "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
        "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
        "vxorps %%ymm12, %%ymm12, %%ymm12\n\t"
        "vxorps %%ymm13, %%ymm13, %%ymm13\n\t"
        "vmovups 0(%[bp]), %%ymm8\n\t"
        "vmovups 32(%[bp]), %%ymm9\n\t"
        "vbroadcastss 64(%[ap],%[stride],2), %%ymm14\n\t"
        "vbroadcastss -64(%[ap]),  %%ymm15\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        KSTEP5
        "dec %k[count]\n\t"
        "jnz 1b\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -64(%[ap],%[stride],2), %%ymm14\n\t"
        "vmovups 0(%[bp],%[stride],1), %%ymm10\n\t"
        "vmovups 32(%[bp],%[stride],1), %%ymm11\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 64(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss -64(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"
        "vbroadcastss 68(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -60(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -60(%[ap],%[stride],2), %%ymm14\n\t"
        "vmovups 0(%[bp],%[stride],2), %%ymm8\n\t"
        "vmovups 32(%[bp],%[stride],2), %%ymm9\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 68(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vbroadcastss -60(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm12\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm13\n\t"
        "vbroadcastss 72(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -56(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -56(%[ap],%[stride],2), %%ymm14\n\t"
        "vmovups -128(%[bp],%[stride],4), %%ymm10\n\t"
        "vmovups -96(%[bp],%[stride],4), %%ymm11\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 72(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss -56(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"
        "vbroadcastss 76(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -52(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -52(%[ap],%[stride],2), %%ymm14\n\t"
        "vmovups 0(%[bp],%[stride],4), %%ymm8\n\t"
        "vmovups 32(%[bp],%[stride],4), %%ymm9\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 76(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vbroadcastss -52(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm12\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm13\n\t"
        "vbroadcastss 80(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -48(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -48(%[ap],%[stride],2), %%ymm14\n\t"
        "vmovups 0(%[bh],%[stride],1), %%ymm10\n\t"
        "vmovups 32(%[bh],%[stride],1), %%ymm11\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 80(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss -48(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"
        "vbroadcastss 84(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -44(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -44(%[ap],%[stride],2), %%ymm14\n\t"
        "vmovups 0(%[bh],%[stride],2), %%ymm8\n\t"
        "vmovups 32(%[bh],%[stride],2), %%ymm9\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 84(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vbroadcastss -44(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm12\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm13\n\t"
        "vbroadcastss 88(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -40(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -40(%[ap],%[stride],2), %%ymm14\n\t"
        "vmovups -128(%[bh],%[stride],4), %%ymm10\n\t"
        "vmovups -96(%[bh],%[stride],4), %%ymm11\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 88(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss -40(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm12\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm13\n\t"
        "vbroadcastss 92(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -36(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -36(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 92(%[ap]),  %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vbroadcastss -36(%[ap],%[stride],4), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm12\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm13\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vmovups %%ymm6, 64(%[cp],%[stride],2)\n\t"
        "vmovups %%ymm7, 96(%[cp],%[stride],2)\n\t"
        "vmovups %%ymm12, -64(%[cp],%[stride],4)\n\t"
        "vmovups %%ymm13, -32(%[cp],%[stride],4)\n\t"
        "vmovups %%ymm0, -64(%[cp])\n\t"
        "vmovups %%ymm1, -32(%[cp])\n\t"
        "vmovups %%ymm4, -64(%[cp],%[stride],2)\n\t"
        "vmovups %%ymm5, -32(%[cp],%[stride],2)\n\t"
        "vmovups %%ymm2, 64(%[cp])\n\t"
        "vmovups %%ymm3, 96(%[cp])\n\t"
        : [ap] "+&r"(ap), [bp] "+&r"(bp), [bh] "+&r"(bh), [count] "+&r"(count)
        : [stride] "r"((size_t)128), [cp] "r"(cp)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory");
}
#undef KSTEP5
#define KSTEP4 \
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -64(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups 0(%[bp],%[stride],1), %%ymm10\n\t"\
        "vmovups 32(%[bp],%[stride],1), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 64(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 68(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -60(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -60(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups 0(%[bp],%[stride],2), %%ymm8\n\t"\
        "vmovups 32(%[bp],%[stride],2), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 68(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 72(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -56(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -56(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups -128(%[bp],%[stride],4), %%ymm10\n\t"\
        "vmovups -96(%[bp],%[stride],4), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 72(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 76(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -52(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -52(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups 0(%[bp],%[stride],4), %%ymm8\n\t"\
        "vmovups 32(%[bp],%[stride],4), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 76(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 80(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -48(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -48(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups 0(%[bh],%[stride],1), %%ymm10\n\t"\
        "vmovups 32(%[bh],%[stride],1), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 80(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 84(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -44(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -44(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups 0(%[bh],%[stride],2), %%ymm8\n\t"\
        "vmovups 32(%[bh],%[stride],2), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 84(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 88(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -40(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -40(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups -128(%[bh],%[stride],4), %%ymm10\n\t"\
        "vmovups -96(%[bh],%[stride],4), %%ymm11\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 88(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 92(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -36(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"\
        "vbroadcastss -36(%[ap],%[stride],2), %%ymm14\n\t"\
        "vmovups 0(%[bh],%[stride],4), %%ymm8\n\t"\
        "vmovups 32(%[bh],%[stride],4), %%ymm9\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"\
        "vbroadcastss 92(%[ap]), %%ymm15\n\t"\
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"\
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"\
        "vbroadcastss 96(%[ap],%[stride],2), %%ymm14\n\t"\
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"\
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"\
        "vbroadcastss -32(%[ap]), %%ymm15\n\t"\
        "add $32, %[ap]\n\t"\
        "add $1024, %[bp]\n\t"\
        "add $1024, %[bh]\n\t"
static __attribute__((always_inline)) inline void tile4(const float *a,const float *b,float*c) {
    size_t ap=(size_t)a+64,bp=(size_t)b,cp=(size_t)c+64;
    size_t bh=bp+512;
    unsigned count=3;
    __asm__ volatile(
        "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
        "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
        "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
        "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
        "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
        "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
        "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
        "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
        "vmovups 0(%[bp]), %%ymm8\n\t"
        "vmovups 32(%[bp]), %%ymm9\n\t"
        "vbroadcastss 64(%[ap],%[stride],2), %%ymm14\n\t"
        "vbroadcastss -64(%[ap]),  %%ymm15\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        KSTEP4
        "dec %k[count]\n\t"
        "jnz 1b\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -64(%[ap],%[stride],2), %%ymm14\n\t"
        "vmovups 0(%[bp],%[stride],1), %%ymm10\n\t"
        "vmovups 32(%[bp],%[stride],1), %%ymm11\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 64(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 68(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -60(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -60(%[ap],%[stride],2), %%ymm14\n\t"
        "vmovups 0(%[bp],%[stride],2), %%ymm8\n\t"
        "vmovups 32(%[bp],%[stride],2), %%ymm9\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 68(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 72(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -56(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -56(%[ap],%[stride],2), %%ymm14\n\t"
        "vmovups -128(%[bp],%[stride],4), %%ymm10\n\t"
        "vmovups -96(%[bp],%[stride],4), %%ymm11\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 72(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 76(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -52(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -52(%[ap],%[stride],2), %%ymm14\n\t"
        "vmovups 0(%[bp],%[stride],4), %%ymm8\n\t"
        "vmovups 32(%[bp],%[stride],4), %%ymm9\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 76(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 80(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -48(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -48(%[ap],%[stride],2), %%ymm14\n\t"
        "vmovups 0(%[bh],%[stride],1), %%ymm10\n\t"
        "vmovups 32(%[bh],%[stride],1), %%ymm11\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 80(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 84(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -44(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -44(%[ap],%[stride],2), %%ymm14\n\t"
        "vmovups 0(%[bh],%[stride],2), %%ymm8\n\t"
        "vmovups 32(%[bh],%[stride],2), %%ymm9\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 84(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 88(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -40(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -40(%[ap],%[stride],2), %%ymm14\n\t"
        "vmovups -128(%[bh],%[stride],4), %%ymm10\n\t"
        "vmovups -96(%[bh],%[stride],4), %%ymm11\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 88(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 92(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm8, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm15, %%ymm3\n\t"
        "vbroadcastss -36(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm7\n\t"
        "vbroadcastss -36(%[ap],%[stride],2), %%ymm14\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm0\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm1\n\t"
        "vbroadcastss 92(%[ap]),  %%ymm15\n\t"
        "vfmadd231ps %%ymm10, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm11, %%ymm14, %%ymm5\n\t"
        "vfmadd231ps %%ymm10, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm11, %%ymm15, %%ymm3\n\t"
        "vmovups %%ymm6, 64(%[cp],%[stride],2)\n\t"
        "vmovups %%ymm7, 96(%[cp],%[stride],2)\n\t"
        "vmovups %%ymm0, -64(%[cp])\n\t"
        "vmovups %%ymm1, -32(%[cp])\n\t"
        "vmovups %%ymm4, -64(%[cp],%[stride],2)\n\t"
        "vmovups %%ymm5, -32(%[cp],%[stride],2)\n\t"
        "vmovups %%ymm2, 64(%[cp])\n\t"
        "vmovups %%ymm3, 96(%[cp])\n\t"
        : [ap] "+&r"(ap), [bp] "+&r"(bp), [bh] "+&r"(bh), [count] "+&r"(count)
        : [stride] "r"((size_t)128), [cp] "r"(cp)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory");
}
#undef KSTEP4
void __attribute__((aligned(64))) challenge_gemm(const float*a,const float*b,float*c,int m,int n,int k) {
    if (__builtin_expect((m^32)|(n^32)|(k^32),0)) {rectangular(a,b,c,m,n,k);return;}
    for (int j=0;j<32;j+=16) {
        int i=0;
        #pragma GCC unroll 1
        for(int tile=0;tile<4;++tile,i+=5) tile5(a+i*32,b+j,c+i*32+j);
        #pragma GCC unroll 1
        for(int tile=0;tile<3;++tile,i+=4) tile4(a+i*32,b+j,c+i*32+j);
    }
}
