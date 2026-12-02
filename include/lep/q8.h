#ifndef LEP_Q8_H
#define LEP_Q8_H
#include <stddef.h>
#include <stdint.h>

enum { LEP_Q8_VALUES = 32, LEP_Q8_BYTES = 34 };

/* Encoded bytes, not a packed struct: independent of alignment and host endian. */
float lep_half_to_f32(uint16_t bits);
uint16_t lep_q8_scale(const uint8_t *block);
int lep_i8(uint8_t encoded);
int32_t lep_q8_dot_i32(const uint8_t *x, const uint8_t *y);
double lep_q8_dot_scalar(const uint8_t *x, const uint8_t *y, size_t blocks);

#endif
