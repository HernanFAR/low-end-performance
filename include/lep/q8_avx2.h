#ifndef LEP_Q8_AVX2_H
#define LEP_Q8_AVX2_H
#include "lep/q8.h"
/* Dispatch from baseline ISA code; never call AVX2 functions before this check. */
int lep_cpu_avx2(void);
/* Extra guard for F16C code, including OS AVX state support. */
int lep_cpu_f16c(void);
int32_t lep_q8_dot_i32_avx2(const uint8_t *x, const uint8_t *y);
double lep_q8_dot_avx2(const uint8_t *x, const uint8_t *y, size_t blocks);
#endif
