#include "lep/fixture.h"
#include "lep/q8.h"

uint32_t lep_random(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return *s = x;
}
void lep_fixture(uint8_t *p, size_t blocks, uint32_t *state) {
    for (size_t b = 0; b < blocks; ++b) {
        uint8_t *q = p + b * LEP_Q8_BYTES;
        uint32_t r = lep_random(state);
        /* finite normal half scales, 2^-12 to < 2^1, signed */
        uint16_t h = (uint16_t)((r & 0x8000u) | (((r >> 16) % 13u + 3u) << 10) | (r & 1023u));
        q[0] = (uint8_t)h; q[1] = (uint8_t)(h >> 8);
        for (size_t i = 2; i < LEP_Q8_BYTES; ++i)
            q[i] = (uint8_t)lep_random(state);
    }
}
uint64_t lep_fixture_hash(const uint8_t *p, size_t bytes, uint64_t prior) {
    for (size_t i = 0; i < bytes; ++i) {
        prior ^= p[i]; prior *= UINT64_C(1099511628211);
    }
    return prior;
}
