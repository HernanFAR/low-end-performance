#include "lep/q8_avx2.h"
#include <immintrin.h>

int32_t lep_q8_dot_i32_avx2(const uint8_t *x, const uint8_t *y) {
    const __m256i a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(x + 2)));
    const __m256i a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(x + 18)));
    const __m256i b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(y + 2)));
    const __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(y + 18)));
    const __m256i sums = _mm256_add_epi32(_mm256_madd_epi16(a0,b0), _mm256_madd_epi16(a1,b1));
    int32_t lanes[8];
    _mm256_storeu_si256((__m256i *)(void *)lanes, sums);
    int32_t s = 0;
    for (int i = 0; i < 8; ++i) s += lanes[i];
    return s;
}
double lep_q8_dot_avx2(const uint8_t *x, const uint8_t *y, size_t blocks) {
    double s = 0.0;
    for (size_t b = 0; b < blocks; ++b) {
        const uint8_t *xb = x + b * LEP_Q8_BYTES;
        const uint8_t *yb = y + b * LEP_Q8_BYTES;
        const double d = (double)lep_half_to_f32(lep_q8_scale(xb)) *
                         (double)lep_half_to_f32(lep_q8_scale(yb));
        s += d * (double)lep_q8_dot_i32_avx2(xb, yb);
    }
    return s;
}
