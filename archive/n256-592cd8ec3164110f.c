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

static __attribute__((always_inline)) inline void k6v2(const float *a, const float *b,float *c) {
    __UINTPTR_TYPE__ ap=(__UINTPTR_TYPE__)a+64,bp=(__UINTPTR_TYPE__)b+128;
    int reps=8;
    __asm__ volatile(
        "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
        "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
        "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
        "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
        "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
        "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
        "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
        "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
        "vxorps %%ymm8, %%ymm8, %%ymm8\n\t"
        "vxorps %%ymm9, %%ymm9, %%ymm9\n\t"
        "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
        "vxorps %%ymm11, %%ymm11, %%ymm11\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vmovaps -128(%[bp]), %%ymm12\n\t"
        "vmovaps -96(%[bp]), %%ymm13\n\t"
        "vbroadcastss -64(%[ap]), %%ymm14\n\t"
        "vbroadcastss -32(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 0(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 32(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 64(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vbroadcastss 96(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm8\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm9\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm10\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm11\n\t"
        "vmovaps -64(%[bp]), %%ymm12\n\t"
        "vmovaps -32(%[bp]), %%ymm13\n\t"
        "vbroadcastss -60(%[ap]), %%ymm14\n\t"
        "vbroadcastss -28(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 4(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 36(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 68(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vbroadcastss 100(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm8\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm9\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm10\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm11\n\t"
        "vmovaps 0(%[bp]), %%ymm12\n\t"
        "vmovaps 32(%[bp]), %%ymm13\n\t"
        "vbroadcastss -56(%[ap]), %%ymm14\n\t"
        "vbroadcastss -24(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 8(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 40(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 72(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vbroadcastss 104(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm8\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm9\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm10\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm11\n\t"
        "vmovaps 64(%[bp]), %%ymm12\n\t"
        "vmovaps 96(%[bp]), %%ymm13\n\t"
        "vbroadcastss -52(%[ap]), %%ymm14\n\t"
        "vbroadcastss -20(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 12(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 44(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 76(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vbroadcastss 108(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm8\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm9\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm10\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm11\n\t"
        "vmovaps 128(%[bp]), %%ymm12\n\t"
        "vmovaps 160(%[bp]), %%ymm13\n\t"
        "vbroadcastss -48(%[ap]), %%ymm14\n\t"
        "vbroadcastss -16(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 16(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 48(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 80(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vbroadcastss 112(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm8\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm9\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm10\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm11\n\t"
        "vmovaps 192(%[bp]), %%ymm12\n\t"
        "vmovaps 224(%[bp]), %%ymm13\n\t"
        "vbroadcastss -44(%[ap]), %%ymm14\n\t"
        "vbroadcastss -12(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 20(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 52(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 84(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vbroadcastss 116(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm8\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm9\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm10\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm11\n\t"
        "vmovaps 256(%[bp]), %%ymm12\n\t"
        "vmovaps 288(%[bp]), %%ymm13\n\t"
        "vbroadcastss -40(%[ap]), %%ymm14\n\t"
        "vbroadcastss -8(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 24(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 56(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 88(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vbroadcastss 120(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm8\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm9\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm10\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm11\n\t"
        "vmovaps 320(%[bp]), %%ymm12\n\t"
        "vmovaps 352(%[bp]), %%ymm13\n\t"
        "vbroadcastss -36(%[ap]), %%ymm14\n\t"
        "vbroadcastss -4(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm0\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm1\n\t"
        "vbroadcastss 28(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm2\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm3\n\t"
        "vbroadcastss 60(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm4\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm5\n\t"
        "vbroadcastss 92(%[ap]), %%ymm14\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm6\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm7\n\t"
        "vbroadcastss 124(%[ap]), %%ymm15\n\t"
        "vfmadd231ps %%ymm12, %%ymm14, %%ymm8\n\t"
        "vfmadd231ps %%ymm13, %%ymm14, %%ymm9\n\t"
        "vfmadd231ps %%ymm12, %%ymm15, %%ymm10\n\t"
        "vfmadd231ps %%ymm13, %%ymm15, %%ymm11\n\t"
        "add $192, %[ap]\n\t"
        "add $512, %[bp]\n\t"
        "dec %k[reps]\n\t"
        "jnz 1b\n\t"
        "vmovups %%ymm0, 0(%[dst])\n\t"
        "vmovups %%ymm1, 32(%[dst])\n\t"
        "vmovups %%ymm2, 256(%[dst])\n\t"
        "vmovups %%ymm3, 288(%[dst])\n\t"
        "vmovups %%ymm4, 512(%[dst])\n\t"
        "vmovups %%ymm5, 544(%[dst])\n\t"
        "vmovups %%ymm6, 768(%[dst])\n\t"
        "vmovups %%ymm7, 800(%[dst])\n\t"
        "vmovups %%ymm8, 1024(%[dst])\n\t"
        "vmovups %%ymm9, 1056(%[dst])\n\t"
        "vmovups %%ymm10, 1280(%[dst])\n\t"
        "vmovups %%ymm11, 1312(%[dst])\n\t"
        : [ap] "+&r" (ap), [bp] "+&r" (bp), [reps] "+&r" (reps)
        : [dst] "r" (c)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory");
}

static __attribute__((always_inline)) inline void k4v2(const float *a, const float *b,float *c) {
    __UINTPTR_TYPE__ ap=(__UINTPTR_TYPE__)a+64,bp=(__UINTPTR_TYPE__)b+128;
    int reps=8;
    __asm__ volatile(
        "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
        "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
        "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
        "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
        "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
        "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
        "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
        "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vmovaps -128(%[bp]), %%ymm8\n\t"
        "vmovaps -96(%[bp]), %%ymm9\n\t"
        "vbroadcastss -64(%[ap]), %%ymm10\n\t"
        "vbroadcastss -32(%[ap]), %%ymm11\n\t"
        "vbroadcastss 0(%[ap]), %%ymm12\n\t"
        "vbroadcastss 32(%[ap]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm1\n\t"
        "vfmadd231ps %%ymm8, %%ymm11, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm11, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
        "vmovaps -64(%[bp]), %%ymm8\n\t"
        "vmovaps -32(%[bp]), %%ymm9\n\t"
        "vbroadcastss -60(%[ap]), %%ymm10\n\t"
        "vbroadcastss -28(%[ap]), %%ymm11\n\t"
        "vbroadcastss 4(%[ap]), %%ymm12\n\t"
        "vbroadcastss 36(%[ap]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm1\n\t"
        "vfmadd231ps %%ymm8, %%ymm11, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm11, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
        "vmovaps 0(%[bp]), %%ymm8\n\t"
        "vmovaps 32(%[bp]), %%ymm9\n\t"
        "vbroadcastss -56(%[ap]), %%ymm10\n\t"
        "vbroadcastss -24(%[ap]), %%ymm11\n\t"
        "vbroadcastss 8(%[ap]), %%ymm12\n\t"
        "vbroadcastss 40(%[ap]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm1\n\t"
        "vfmadd231ps %%ymm8, %%ymm11, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm11, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
        "vmovaps 64(%[bp]), %%ymm8\n\t"
        "vmovaps 96(%[bp]), %%ymm9\n\t"
        "vbroadcastss -52(%[ap]), %%ymm10\n\t"
        "vbroadcastss -20(%[ap]), %%ymm11\n\t"
        "vbroadcastss 12(%[ap]), %%ymm12\n\t"
        "vbroadcastss 44(%[ap]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm1\n\t"
        "vfmadd231ps %%ymm8, %%ymm11, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm11, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
        "vmovaps 128(%[bp]), %%ymm8\n\t"
        "vmovaps 160(%[bp]), %%ymm9\n\t"
        "vbroadcastss -48(%[ap]), %%ymm10\n\t"
        "vbroadcastss -16(%[ap]), %%ymm11\n\t"
        "vbroadcastss 16(%[ap]), %%ymm12\n\t"
        "vbroadcastss 48(%[ap]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm1\n\t"
        "vfmadd231ps %%ymm8, %%ymm11, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm11, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
        "vmovaps 192(%[bp]), %%ymm8\n\t"
        "vmovaps 224(%[bp]), %%ymm9\n\t"
        "vbroadcastss -44(%[ap]), %%ymm10\n\t"
        "vbroadcastss -12(%[ap]), %%ymm11\n\t"
        "vbroadcastss 20(%[ap]), %%ymm12\n\t"
        "vbroadcastss 52(%[ap]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm1\n\t"
        "vfmadd231ps %%ymm8, %%ymm11, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm11, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
        "vmovaps 256(%[bp]), %%ymm8\n\t"
        "vmovaps 288(%[bp]), %%ymm9\n\t"
        "vbroadcastss -40(%[ap]), %%ymm10\n\t"
        "vbroadcastss -8(%[ap]), %%ymm11\n\t"
        "vbroadcastss 24(%[ap]), %%ymm12\n\t"
        "vbroadcastss 56(%[ap]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm1\n\t"
        "vfmadd231ps %%ymm8, %%ymm11, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm11, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
        "vmovaps 320(%[bp]), %%ymm8\n\t"
        "vmovaps 352(%[bp]), %%ymm9\n\t"
        "vbroadcastss -36(%[ap]), %%ymm10\n\t"
        "vbroadcastss -4(%[ap]), %%ymm11\n\t"
        "vbroadcastss 28(%[ap]), %%ymm12\n\t"
        "vbroadcastss 60(%[ap]), %%ymm13\n\t"
        "vfmadd231ps %%ymm8, %%ymm10, %%ymm0\n\t"
        "vfmadd231ps %%ymm9, %%ymm10, %%ymm1\n\t"
        "vfmadd231ps %%ymm8, %%ymm11, %%ymm2\n\t"
        "vfmadd231ps %%ymm9, %%ymm11, %%ymm3\n\t"
        "vfmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
        "vfmadd231ps %%ymm9, %%ymm12, %%ymm5\n\t"
        "vfmadd231ps %%ymm8, %%ymm13, %%ymm6\n\t"
        "vfmadd231ps %%ymm9, %%ymm13, %%ymm7\n\t"
        "add $128, %[ap]\n\t"
        "add $512, %[bp]\n\t"
        "dec %k[reps]\n\t"
        "jnz 1b\n\t"
        "vmovups %%ymm0, 0(%[dst])\n\t"
        "vmovups %%ymm1, 32(%[dst])\n\t"
        "vmovups %%ymm2, 256(%[dst])\n\t"
        "vmovups %%ymm3, 288(%[dst])\n\t"
        "vmovups %%ymm4, 512(%[dst])\n\t"
        "vmovups %%ymm5, 544(%[dst])\n\t"
        "vmovups %%ymm6, 768(%[dst])\n\t"
        "vmovups %%ymm7, 800(%[dst])\n\t"
        : [ap] "+&r" (ap), [bp] "+&r" (bp), [reps] "+&r" (reps)
        : [dst] "r" (c)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory");
}
static __attribute__((noinline)) void leaf(const float *a,const float *b,float *c) {
    for(int j=0; j<64;j+=16) {
        for(int i=0;i<60;i+=6) k6v2(a+i*64,b+j*64,c+i*64+j);
        for(int i=60;i<64;i+=4) k4v2(a+i*64,b+j*64,c+i*64+j);
    }
}

static __attribute__((noinline)) void mul_128(const float *restrict a, const float *restrict b, float *restrict c) {
    enum { z=4096 };
    _Alignas(64) float x[z],y[z],p[z];
    const float *a12=a+z, *a21=a+2*z, *a22=a+3*z;
    const float *b12=b+z, *b21=b+2*z, *b22=b+3*z;
    float *c12=c+z,*c21=c+2*z,*c22=c+3*z;
    leaf(a,b,c);
    for(int i=0;i<z;++i) { x[i]=a[i]-a21[i]; y[i]=b22[i]-b12[i]; }
    leaf(x,y,c21);
    for(int i=0;i<z;++i) { x[i]=a21[i]+a22[i]; y[i]=b12[i]-b[i]; }
    leaf(x,y,c22);
    for(int i=0;i<z;++i) { x[i]-=a[i]; y[i]=b22[i]-y[i]; }
    leaf(x,y,c12);
    for(int i=0;i<z;++i) { x[i]=a12[i]-x[i]; y[i]-=b21[i]; }
    leaf(x,b22,p);
    for(int i=0;i<z;++i) { float u2=c[i]+c12[i]; c21[i]+=u2; c12[i]=(u2+c22[i])+p[i]; c22[i]+=c21[i]; }
    leaf(a22,y,p);
    for(int i=0;i<z;++i) c21[i]-=p[i];
    leaf(a12,b21,p);
    for(int i=0;i<z;++i) c[i]+=p[i];
}

static __attribute__((noinline)) void mul_256(const float *restrict a, const float *restrict b, float *restrict c) {
    enum { z=16384 };
    _Alignas(64) float x[z],y[z],p[z];
    const float *a12=a+z, *a21=a+2*z, *a22=a+3*z;
    const float *b12=b+z, *b21=b+2*z, *b22=b+3*z;
    float *c12=c+z,*c21=c+2*z,*c22=c+3*z;
    mul_128(a,b,c);
    for(int i=0;i<z;++i) { x[i]=a[i]-a21[i]; y[i]=b22[i]-b12[i]; }
    mul_128(x,y,c21);
    for(int i=0;i<z;++i) { x[i]=a21[i]+a22[i]; y[i]=b12[i]-b[i]; }
    mul_128(x,y,c22);
    for(int i=0;i<z;++i) { x[i]-=a[i]; y[i]=b22[i]-y[i]; }
    mul_128(x,y,c12);
    for(int i=0;i<z;++i) { x[i]=a12[i]-x[i]; y[i]-=b21[i]; }
    mul_128(x,b22,p);
    for(int i=0;i<z;++i) { float u2=c[i]+c12[i]; c21[i]+=u2; c12[i]=(u2+c22[i])+p[i]; c22[i]+=c21[i]; }
    mul_128(a22,y,p);
    for(int i=0;i<z;++i) c21[i]-=p[i];
    mul_128(a12,b21,p);
    for(int i=0;i<z;++i) c[i]+=p[i];
}

static inline void packa_64(const float *restrict a,float *restrict d){
    for(int i=0; i<64;i+=6) {
        int rows=i+6<=64?6:64-i;
        for(int k=0;k<64;k+=8)
            for(int m=0;m<rows;++m)
                __builtin_memcpy(d+i*64+k*rows+m*8,a+(i+m)*256+k,8*sizeof(float));
    }
}
static inline void packb_64(const float *restrict b,float *restrict d){
    for(int j=0;j<64;j+=16) {
        const int cols=j+16<=64?16:64-j;
        for(int k=0;k<64;++k) __builtin_memcpy(d+j*64+k*cols,b+k*256+j,cols*sizeof(float));
    }
}
static inline void unpack_64(const float *restrict s,float *restrict c){
    for(int i=0; i<64;++i) __builtin_memcpy(c+i*256,s+i*64,64*sizeof(float));
}
static inline void packa_128(const float *restrict s,float *restrict d) {
    packa_64(s+0,d+0);
    packa_64(s+64,d+4096);
    packa_64(s+16384,d+8192);
    packa_64(s+16448,d+12288);
}
static inline void packb_128(const float *restrict s,float *restrict d) {
    packb_64(s+0,d+0);
    packb_64(s+64,d+4096);
    packb_64(s+16384,d+8192);
    packb_64(s+16448,d+12288);
}
static inline void unpack_128(const float *restrict s,float *restrict d) {
    unpack_64(s+0,d+0);
    unpack_64(s+4096,d+64);
    unpack_64(s+8192,d+16384);
    unpack_64(s+12288,d+16448);
}
static inline void packa_256(const float *restrict s,float *restrict d) {
    packa_128(s+0,d+0);
    packa_128(s+128,d+16384);
    packa_128(s+32768,d+32768);
    packa_128(s+32896,d+49152);
}
static inline void packb_256(const float *restrict s,float *restrict d) {
    packb_128(s+0,d+0);
    packb_128(s+128,d+16384);
    packb_128(s+32768,d+32768);
    packb_128(s+32896,d+49152);
}
static inline void unpack_256(const float *restrict s,float *restrict d) {
    unpack_128(s+0,d+0);
    unpack_128(s+16384,d+128);
    unpack_128(s+32768,d+32768);
    unpack_128(s+49152,d+32896);
}

void challenge_gemm(const float *restrict a,const float *restrict b,float *restrict c,int m,int n,int k){
    if(__builtin_expect(m!=256||n!=256||k!=256,0)){rectangular(a,b,c,m,n,k);return;}
    _Alignas(64) float A[65536], B[65536], C[65536];
    packa_256(a,A); packb_256(b,B);
    mul_256(A,B,C); unpack_256(C,c);
}
