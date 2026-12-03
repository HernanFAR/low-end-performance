#ifndef LEP_QWEN06_H
#define LEP_QWEN06_H
#include "lep/transformer.h"
enum { LEP_QW_H=1024, LEP_QW_QH=16, LEP_QW_KVH=8, LEP_QW_D=128,
       LEP_QW_Q=2048, LEP_QW_FF=3072, LEP_QW_LAYERS=28, LEP_QW_VOCAB=151936, LEP_QW_MAX_CTX=40960 };
typedef struct {
    lep_matrix q,k,v,o,gate,up,down;
    float attn_norm[LEP_QW_H],ffn_norm[LEP_QW_H],q_norm[LEP_QW_D],k_norm[LEP_QW_D];
} lep_qwen_layer;
typedef struct {
    float norm[LEP_QW_H],q[LEP_QW_Q],k[LEP_QW_H],v[LEP_QW_H],att[LEP_QW_Q],
          proj[LEP_QW_H],gate[LEP_QW_FF],up[LEP_QW_FF];
    uint8_t scratch[LEP_QW_FF*2];
    float *scores;
    size_t scores_count;
} lep_qwen_workspace;
int lep_qwen_layer_step(const lep_qwen_layer *layer,float h[LEP_QW_H],
                        uint16_t *cache_k,uint16_t *cache_v,size_t capacity,
                        size_t pos,lep_qwen_workspace *work);
typedef enum { LEP_QWEN_SCALAR=0, LEP_QWEN_AVX2=1, LEP_QWEN_AVX2_F16C=2 } lep_qwen_backend;
/* Explicit dispatch; unsupported ISA never executes AVX2 instructions. */
int lep_qwen_backend_available(lep_qwen_backend backend);
int lep_qwen_layer_step_backend(const lep_qwen_layer *layer,float h[LEP_QW_H],
                         uint16_t *cache_k,uint16_t *cache_v,size_t capacity,
                         size_t pos,lep_qwen_workspace *work,lep_qwen_backend backend);
typedef struct lep_qwen_model lep_qwen_model;
typedef struct lep_qwen_context lep_qwen_context;
typedef int (*lep_qwen_trace)(void *user,unsigned layer,const float *x,size_t count);
/* Model maps the same validated file descriptor read-only. Caller verifies SHA externally. */
lep_qwen_model *lep_qwen_model_open(const char *path,char *error,size_t error_cap);
void lep_qwen_model_close(lep_qwen_model *m);
lep_qwen_context *lep_qwen_context_new(const lep_qwen_model *m,size_t capacity);
lep_qwen_context *lep_qwen_context_new_backend(const lep_qwen_model *m,size_t capacity,lep_qwen_backend backend);
void lep_qwen_context_free(lep_qwen_context *c);
void lep_qwen_context_reset(lep_qwen_context *c);
size_t lep_qwen_position(const lep_qwen_context *c);
/* layer trace 0..27 after residual; 28 = final normalization. logits NULL skips head. */
int lep_qwen_step(lep_qwen_context *c,uint32_t token,float *logits,size_t logits_count,
                  lep_qwen_trace trace,void *user);
#endif
