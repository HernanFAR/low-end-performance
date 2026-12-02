#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif
#include "lep/q8.h"
#include "lep/fixture.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_seconds(void) {
    LARGE_INTEGER c, f;
    if (!QueryPerformanceFrequency(&f) || !QueryPerformanceCounter(&c)) abort();
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
static double now_seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) abort();
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
#endif
enum { ROWS = 512, PASSES = 8, WARMUP = 2, SAMPLES = 9 };

static double scan(const uint8_t *weights, const uint8_t *input, size_t blocks) {
    double checksum = 0.0;
    size_t stride = blocks * LEP_Q8_BYTES;
    for (size_t p = 0; p < PASSES; ++p)
        for (size_t row = 0; row < ROWS; ++row)
            checksum += lep_q8_dot_scalar(weights + row * stride, input, blocks);
    return checksum;
}
int main(void) {
    static const size_t dims[] = {1024, 2048, 3072};
    volatile double sink = 0.0;
    for (size_t j = 0; j < sizeof dims / sizeof dims[0]; ++j) {
        size_t n = dims[j], blocks = n / LEP_Q8_VALUES;
        size_t stride = blocks * LEP_Q8_BYTES, bytes = stride * ROWS;
        uint8_t *weights = malloc(bytes), *input = malloc(stride);
        if (!weights || !input) { free(weights); free(input); return 2; }
        uint32_t state = UINT32_C(0x8159a4d3) ^ (uint32_t)n;
        lep_fixture(weights, blocks * ROWS, &state);
        lep_fixture(input, blocks, &state);
        uint64_t hash = lep_fixture_hash(weights, bytes, LEP_FNV_OFFSET);
        hash = lep_fixture_hash(input, stride, hash);
        for (int warm = 0; warm < WARMUP; ++warm) sink = scan(weights, input, blocks);
        for (int sample = 0; sample < SAMPLES; ++sample) {
            double t = now_seconds();
            double value = scan(weights, input, blocks);
            double dt = now_seconds() - t;
            sink = value;
            if (!(dt > 0.0) || !isfinite(value)) { free(weights); free(input); return 3; }
            printf("{\"dimension\":%zu,\"rows\":%d,\"passes\":%d,\"sample\":%d,"
                   "\"seconds\":%.17g,\"dots\":%d,\"weight_bytes\":%zu,"
                   "\"fixture_fnv64\":\"%016" PRIx64 "\",\"checksum\":%.17g}\n",
                   n, ROWS, PASSES, sample, dt, ROWS*PASSES, bytes*PASSES, hash, value);
            fflush(stdout);
        }
        free(weights); free(input);
    }
    (void)sink;
    return 0;
}
