/* Extends rpinho #155 at https://autoprize.org/api/submission?id=155.
   Interchange the two Winograd factors in alternating column lanes during B packing.
   A single 64-bit load broadcasts both adjacent A entries for each paired row. */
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

static float Bp128[128 * 16] __attribute__((aligned(64)));
static float xi128[128] __attribute__((aligned(64)));
static float neg_eta128[16] __attribute__((aligned(64)));

static inline __attribute__((always_inline)) void compute_xi_4rows_k84(
    const float * restrict A, float * restrict out) {
    __m256 a0 = _mm256_loadu_ps(A +   0), a1 = _mm256_loadu_ps(A + 128);
    __m256 a2 = _mm256_loadu_ps(A + 256), a3 = _mm256_loadu_ps(A + 384);
    __m256 p01 = _mm256_mul_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD));
    __m256 p23 = _mm256_mul_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD));

    for (int k = 8; k < 80; k += 8) {
        a0 = _mm256_loadu_ps(A +   0 + k); a1 = _mm256_loadu_ps(A + 128 + k);
        a2 = _mm256_loadu_ps(A + 256 + k); a3 = _mm256_loadu_ps(A + 384 + k);
        p01 = _mm256_fmadd_ps(_mm256_shuffle_ps(a0, a1, 0x88), _mm256_shuffle_ps(a0, a1, 0xDD), p01);
        p23 = _mm256_fmadd_ps(_mm256_shuffle_ps(a2, a3, 0x88), _mm256_shuffle_ps(a2, a3, 0xDD), p23);
    }
    __m128 s01 = _mm_add_ps(_mm256_castps256_ps128(p01), _mm256_extractf128_ps(p01, 1));
    __m128 s23 = _mm_add_ps(_mm256_castps256_ps128(p23), _mm256_extractf128_ps(p23, 1));

    /* Pairs (80,81) and (82,83) */
    __m128 t0 = _mm_loadu_ps(A +   0 + 80), t1 = _mm_loadu_ps(A + 128 + 80);
    __m128 t2 = _mm_loadu_ps(A + 256 + 80), t3 = _mm_loadu_ps(A + 384 + 80);
    s01 = _mm_fmadd_ps(_mm_shuffle_ps(t0, t1, 0x88), _mm_shuffle_ps(t0, t1, 0xDD), s01);
    s23 = _mm_fmadd_ps(_mm_shuffle_ps(t2, t3, 0x88), _mm_shuffle_ps(t2, t3, 0xDD), s23);

    __m128 res = _mm_add_ps(_mm_shuffle_ps(s01, s23, 0x88), _mm_shuffle_ps(s01, s23, 0xDD));
    _mm_store_ps(out, res);
}

static __attribute__((noinline)) void pack_b_and_eta_128(const float * restrict Bcol) {
    const float *bt = Bcol;
    const float *bs = Bcol + 84 * 128;
    float *dst = Bp128;
    __m256 e0 = _mm256_setzero_ps();
    __m256 e1 = _mm256_setzero_ps();

    for (int g = 0; g < 20; ++g) {
        /* STD k0 */
        _mm256_store_ps(dst +  0, _mm256_loadu_ps(bs +   0));
        _mm256_store_ps(dst +  8, _mm256_loadu_ps(bs +   8));
        /* TRK pair 0 */
        __m256 u0 = _mm256_loadu_ps(bt +   0), u1 = _mm256_loadu_ps(bt +   8);
        __m256 v0 = _mm256_loadu_ps(bt + 128), v1 = _mm256_loadu_ps(bt + 136);
        _mm256_store_ps(dst + 16, _mm256_blend_ps(u0,v0,0xaa)); _mm256_store_ps(dst + 24, _mm256_blend_ps(u1,v1,0xaa));
        _mm256_store_ps(dst + 32, _mm256_blend_ps(v0,u0,0xaa)); _mm256_store_ps(dst + 40, _mm256_blend_ps(v1,u1,0xaa));
        e0 = _mm256_fmadd_ps(u0, v0, e0);
        e1 = _mm256_fmadd_ps(u1, v1, e1);
        /* STD k1 */
        _mm256_store_ps(dst + 48, _mm256_loadu_ps(bs + 128));
        _mm256_store_ps(dst + 56, _mm256_loadu_ps(bs + 136));
        /* TRK pair 1 */
        u0 = _mm256_loadu_ps(bt + 256); u1 = _mm256_loadu_ps(bt + 264);
        v0 = _mm256_loadu_ps(bt + 384); v1 = _mm256_loadu_ps(bt + 392);
        _mm256_store_ps(dst + 64, _mm256_blend_ps(u0,v0,0xaa)); _mm256_store_ps(dst + 72, _mm256_blend_ps(u1,v1,0xaa));
        _mm256_store_ps(dst + 80, _mm256_blend_ps(v0,u0,0xaa)); _mm256_store_ps(dst + 88, _mm256_blend_ps(v1,u1,0xaa));
        e0 = _mm256_fmadd_ps(u0, v0, e0);
        e1 = _mm256_fmadd_ps(u1, v1, e1);

        bt += 512; bs += 256; dst += 96;
    }
    /* Tail: STD 124, TRK (80,81), STD 125, TRK (82,83), STD 126, STD 127 */
    _mm256_store_ps(dst +  0, _mm256_loadu_ps(bs +   0));
    _mm256_store_ps(dst +  8, _mm256_loadu_ps(bs +   8));
    __m256 u0 = _mm256_loadu_ps(bt +   0), u1 = _mm256_loadu_ps(bt +   8);
    __m256 v0 = _mm256_loadu_ps(bt + 128), v1 = _mm256_loadu_ps(bt + 136);
    _mm256_store_ps(dst + 16, _mm256_blend_ps(u0,v0,0xaa)); _mm256_store_ps(dst + 24, _mm256_blend_ps(u1,v1,0xaa));
    _mm256_store_ps(dst + 32, _mm256_blend_ps(v0,u0,0xaa)); _mm256_store_ps(dst + 40, _mm256_blend_ps(v1,u1,0xaa));
    e0 = _mm256_fmadd_ps(u0, v0, e0);
    e1 = _mm256_fmadd_ps(u1, v1, e1);

    _mm256_store_ps(dst + 48, _mm256_loadu_ps(bs + 128));
    _mm256_store_ps(dst + 56, _mm256_loadu_ps(bs + 136));
    u0 = _mm256_loadu_ps(bt + 256); u1 = _mm256_loadu_ps(bt + 264);
    v0 = _mm256_loadu_ps(bt + 384); v1 = _mm256_loadu_ps(bt + 392);
    _mm256_store_ps(dst + 64, _mm256_blend_ps(u0,v0,0xaa)); _mm256_store_ps(dst + 72, _mm256_blend_ps(u1,v1,0xaa));
    _mm256_store_ps(dst + 80, _mm256_blend_ps(v0,u0,0xaa)); _mm256_store_ps(dst + 88, _mm256_blend_ps(v1,u1,0xaa));
    e0 = _mm256_fmadd_ps(u0, v0, e0);
    e1 = _mm256_fmadd_ps(u1, v1, e1);

    _mm256_store_ps(dst +  96, _mm256_loadu_ps(bs + 256));
    _mm256_store_ps(dst + 104, _mm256_loadu_ps(bs + 264));
    _mm256_store_ps(dst + 112, _mm256_loadu_ps(bs + 384));
    _mm256_store_ps(dst + 120, _mm256_loadu_ps(bs + 392));

    __m256 z = _mm256_setzero_ps();
    _mm256_store_ps(neg_eta128 + 0, _mm256_sub_ps(z, e0));
    _mm256_store_ps(neg_eta128 + 8, _mm256_sub_ps(z, e1));
}

#endif

__attribute__((aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 128) | (N ^ 128) | (K ^ 128)) == 0, 1)) {
        for (int i = 0; i < 128; i += 4) {
            compute_xi_4rows_k84(A + i * 128, xi128 + i);
        }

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
            "vbroadcastsd " #ro "+" #oa "(%[at]), %%ymm12\n\t" \
    "vpermilps $0xb1, %%ymm12, %%ymm13\n\t" \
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

        #pragma GCC unroll 1
        for (int jc = 0; jc < 128; jc += 16) {
            pack_b_and_eta_128(B + jc);
            #pragma GCC unroll 1
            for (int i = 0; i < 128; i += 4) {
                const float *at = A + i * 128;
                const float *as = at + 84;
                const float *bp = Bp128;
                const float *xp = xi128 + i;
                float *cp = C + i * 128 + jc;
                ptrdiff_t gcnt = 10;

                __asm__ __volatile__ (
                    "vmovaps   0(%[ne]), %%ymm8\n\t"
                    "vmovaps  32(%[ne]), %%ymm9\n\t"
                    "vbroadcastss  0(%[xp]), %%ymm12\n\t"
                    "vbroadcastss  4(%[xp]), %%ymm13\n\t"
                    "vsubps %%ymm12, %%ymm8, %%ymm0\n\t"
                    "vbroadcastss  8(%[xp]), %%ymm14\n\t"
                    "vsubps %%ymm12, %%ymm9, %%ymm1\n\t"
                    "vbroadcastss 12(%[xp]), %%ymm15\n\t"
                    "vsubps %%ymm13, %%ymm8, %%ymm2\n\t"
                    "vsubps %%ymm13, %%ymm9, %%ymm3\n\t"
                    "vsubps %%ymm14, %%ymm8, %%ymm4\n\t"
                    "vsubps %%ymm14, %%ymm9, %%ymm5\n\t"
                    "vsubps %%ymm15, %%ymm8, %%ymm6\n\t"
                    "vsubps %%ymm15, %%ymm9, %%ymm7\n\t"

                    ".p2align 5\n\t"
                    "1:\n\t"
                    STD128_K( 0,   0) TRK128_PAIR( 0,  64)
                    STD128_K( 4, 192) TRK128_PAIR( 8, 256)
                    STD128_K( 8, 384) TRK128_PAIR(16, 448)
                    STD128_K(12, 576) TRK128_PAIR(24, 640)
                    "addq $32,  %[at]\n\t"
                    "addq $16,  %[as]\n\t"
                    "addq $768, %[bp]\n\t"
                    "decq %[gcnt]\n\t"
                    "jnz 1b\n\t"

                    /* Tail: STD 124, TRK (80,81), STD 125, TRK (82,83), STD 126, STD 127 */
                    STD128_K( 0,   0)
                    TRK128_PAIR(0, 64)
                    STD128_K( 4, 192)
                    TRK128_PAIR(8, 256)
                    STD128_K( 8, 384)
                    STD128_K(12, 448)

                    "vmovups %%ymm0,    0(%[cp])\n\t"
                    "vmovups %%ymm1,   32(%[cp])\n\t"
                    "vmovups %%ymm2,  512(%[cp])\n\t"
                    "vmovups %%ymm3,  544(%[cp])\n\t"
                    "vmovups %%ymm4, 1024(%[cp])\n\t"
                    "vmovups %%ymm5, 1056(%[cp])\n\t"
                    "vmovups %%ymm6, 1536(%[cp])\n\t"
                    "vmovups %%ymm7, 1568(%[cp])\n\t"
                    : [at] "+r"(at), [as] "+r"(as), [bp] "+r"(bp), [gcnt] "+r"(gcnt)
                    : [cp] "r"(cp), [ne] "r"(neg_eta128), [xp] "r"(xp)
                    : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
                      "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
                );
            }
        }
        #undef STD128_K
        #undef TRK128_ROW
        #undef TRK128_PAIR
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}
