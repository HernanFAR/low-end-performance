#ifndef LEP_Q8_QUANT_H
#define LEP_Q8_QUANT_H
#include <stdint.h>
uint16_t lep_f32_to_half(float x);
/* Finite supported block only; 0 and no output modification on failure. */
int lep_q8_quantize_ref_block(const float x[32],uint8_t out[34]);
#endif
