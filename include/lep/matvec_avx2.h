#ifndef LEP_MATVEC_AVX2_H
#define LEP_MATVEC_AVX2_H
#include "lep/transformer.h"
/* Callable only on an AVX2-capable CPU, checked at runtime. Scalar fallback on non-Q8 matrices. */
int lep_matvec_avx2(const lep_matrix *m,const float *x,float *y,void *scratch,size_t scratch_bytes);
#endif
