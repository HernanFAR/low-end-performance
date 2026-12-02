#include "lep/q8.h"
#include <float.h>
#include <limits.h>
#include <string.h>

_Static_assert(CHAR_BIT == 8, "8-bit bytes required");
_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
               FLT_MAX_EXP == 128, "IEEE binary32 required");

float lep_half_to_f32(uint16_t bits) {
    uint32_t sign = ((uint32_t)bits & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)bits >> 10) & 31u;
    uint32_t mant = (uint32_t)bits & 1023u;
    uint32_t result;
    if (exp == 0) {
        if (mant == 0) {
            result = sign;
        } else {
            uint32_t e = 113u;
            while ((mant & 1024u) == 0) {
                mant <<= 1;
                --e;
            }
            result = sign | (e << 23) | ((mant & 1023u) << 13);
        }
    } else if (exp == 31u) {
        result = sign | 0x7f800000u | (mant << 13);
    } else {
        result = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &result, sizeof f);
    return f;
}

uint16_t lep_q8_scale(const uint8_t *b) {
    return (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
}
int lep_i8(uint8_t q) {
    return q < 128u ? (int)q : (int)q - 256;
}
int32_t lep_q8_dot_i32(const uint8_t *x, const uint8_t *y) {
    int32_t s = 0;
    for (size_t i = 2; i < LEP_Q8_BYTES; ++i)
        s += lep_i8(x[i]) * lep_i8(y[i]);
    return s;
}
double lep_q8_dot_scalar(const uint8_t *x, const uint8_t *y, size_t blocks) {
    double s = 0.0;
    for (size_t b = 0; b < blocks; ++b) {
        const uint8_t *xb = x + b * LEP_Q8_BYTES;
        const uint8_t *yb = y + b * LEP_Q8_BYTES;
        const double d = (double)lep_half_to_f32(lep_q8_scale(xb)) *
                         (double)lep_half_to_f32(lep_q8_scale(yb));
        s += d * (double)lep_q8_dot_i32(xb, yb);
    }
    return s;
}
