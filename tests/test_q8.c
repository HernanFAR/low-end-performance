#include "lep/q8.h"
#include "lep/fixture.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)

static long double oracle_half(uint16_t h) {
    unsigned exp = (h >> 10) & 31u, mant = h & 1023u;
    long double v;
    if (exp == 31u) v = mant ? NAN : INFINITY;
    else if (exp == 0u) v = ldexpl((long double)mant, -24);
    else v = ldexpl((long double)(1024u + mant), (int)exp - 25);
    return (h & 0x8000u) ? -v : v;
}
static int oracle_signed(uint8_t x) {
    return (int)(x & 127u) - (int)(x & 128u);
}
static long double oracle_dot(const uint8_t *x, const uint8_t *y, size_t blocks, long double *magnitude) {
    long double sum = 0.0L;
    *magnitude = 0.0L;
    for (size_t b = 0; b < blocks; ++b) {
        const uint8_t *p = x + b * 34, *q = y + b * 34;
        long double sx = oracle_half((uint16_t)(p[0] + 256u * p[1]));
        long double sy = oracle_half((uint16_t)(q[0] + 256u * q[1]));
        for (size_t i = 0; i < 32; ++i) {
            long double term = (sx * oracle_signed(p[i + 2])) *
                               (sy * oracle_signed(q[i + 2]));
            sum += term;
            *magnitude += fabsl(term);
        }
    }
    return sum;
}
int main(void) {
    for (unsigned h = 0; h <= 65535u; ++h) {
        float actual = lep_half_to_f32((uint16_t)h);
        long double expected = oracle_half((uint16_t)h);
        if (isnan(expected)) REQUIRE(isnan(actual));
        else {
            REQUIRE((long double)actual == expected);
            REQUIRE(!!signbit(actual) == !!signbit(expected));
        }
    }
    uint8_t x[34], y[34];
    x[0] = y[0] = 0; x[1] = y[1] = 0x3c;
    for (unsigned a = 0; a < 256u; ++a)
        for (unsigned b = 0; b < 256u; ++b) {
            memset(x + 2, (int)a, 32);
            memset(y + 2, (int)b, 32);
            int32_t expected = 32 * oracle_signed((uint8_t)a) * oracle_signed((uint8_t)b);
            REQUIRE(lep_q8_dot_i32(x, y) == expected);
            REQUIRE(lep_q8_dot_scalar(x, y, 1) == expected);
        }
    REQUIRE(lep_q8_dot_scalar(NULL, NULL, 0) == 0.0);
    uint8_t xs[96*34+1], ys[96*34+3];
    uint32_t state = UINT32_C(0x8159a4d3);
    for (size_t trial = 0; trial < 96; ++trial) {
        size_t blocks = 1 + trial;
        lep_fixture(xs + 1, blocks, &state);
        lep_fixture(ys + 3, blocks, &state);
        /* zero and smallest subnormal scales */
        xs[1] = (uint8_t)(trial & 1); xs[2] = 0;
        ys[3] = 0xff; ys[4] = 0x7b; /* largest finite half */
        long double mag;
        long double expected = oracle_dot(xs + 1, ys + 3, blocks, &mag);
        long double got = lep_q8_dot_scalar(xs + 1, ys + 3, blocks);
        REQUIRE(fabsl(got - expected) <= 1e-12L * fmaxl(1.0L, mag));
    }
    puts("q8: 65536 half encodings; 65536 signed pairs; 96 unaligned multi-block trials; zero-length passed");
    return 0;
}
