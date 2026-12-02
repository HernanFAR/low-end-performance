#ifndef LEP_TRANSFORMER_H
#define LEP_TRANSFORMER_H
#include "lep/gguf.h"
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const uint8_t *data;
    size_t bytes, rows, cols;
    uint32_t type;
} lep_matrix;
int lep_matrix_valid(const lep_matrix *m);
size_t lep_matrix_scratch(const lep_matrix *m);
int lep_matrix_row(const lep_matrix *m,size_t row,float *out);
int lep_matvec(const lep_matrix *m,const float *x,float *y,void *scratch,size_t scratch_bytes);
int lep_matmul(const lep_matrix *m,const float *x,size_t batch,float *y,void *scratch,size_t scratch_bytes);
int lep_rmsnorm(const float *x,const float *gamma,size_t n,float eps,float *out);
float lep_silu(float x);
int lep_swiglu(const float *gate,const float *up,size_t n,float *out);
int lep_rope_neox(float *x,size_t heads,size_t d,uint32_t pos,float base);
int lep_softmax(const float *x,size_t n,float *out);
/* Scratch is positions floats; binary16 K/V are numeric uint16_t bit patterns. */
int lep_gqa(const float *q,const uint16_t *k,const uint16_t *v,size_t positions,
            size_t q_heads,size_t kv_heads,size_t d,int round_f16,
            float *out,float *scratch,size_t scratch_count);
#endif
