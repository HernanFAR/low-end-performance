#ifndef LEP_MATVEC_F16C_H
#define LEP_MATVEC_F16C_H
#include "lep/transformer.h"
/* F16C candidate V0003, preserves sequential double accumulation per output row.
   Caller checks ISA support; unavailable F16C must never be executed. */
int lep_matvec_f16c(const lep_matrix *m,const float *x,float *y,void *scratch,size_t scratch_bytes);
#endif
