#ifndef LEP_QWEN_PROFILE_H
#define LEP_QWEN_PROFILE_H
#include "lep/qwen06.h"
/* r001: explicit, opt-in wall-time profiling. Units are seconds. */
typedef enum {
    LEP_P_EMBED=0,
    LEP_P_ATTN_NORM,
    LEP_P_Q,
    LEP_P_K,
    LEP_P_V,
    LEP_P_QK_NORM,
    LEP_P_ROPE,
    LEP_P_KV,
    LEP_P_GQA,
    LEP_P_O,
    LEP_P_ATTN_RESIDUAL,
    LEP_P_FFN_NORM,
    LEP_P_GATE,
    LEP_P_UP,
    LEP_P_SWIGLU,
    LEP_P_DOWN,
    LEP_P_FFN_RESIDUAL,
    LEP_P_FINAL_NORM,
    LEP_P_HEAD,
    LEP_P_STAGES
} lep_qwen_profile_stage;
typedef struct {
    /* Accumulate: caller zero-initializes before a sequence. */
    double stage_seconds[LEP_P_STAGES];
    double layer_seconds[LEP_QW_LAYERS][LEP_P_STAGES];
    unsigned stage_events[LEP_P_STAGES];
    double total_seconds;
    size_t steps;
} lep_qwen_profile;
const char *lep_qwen_profile_stage_name(unsigned stage);
/* Same numerical path as lep_qwen_step, with opt-in phase timers. */
int lep_qwen_step_profiled(lep_qwen_context *c,uint32_t token,float *logits,size_t logits_count,
                            lep_qwen_profile *profile);
int lep_qwen_layer_step_backend_profiled(const lep_qwen_layer *layer,float h[LEP_QW_H],
                           uint16_t *cache_k,uint16_t *cache_v,size_t capacity,size_t pos,
                           lep_qwen_workspace *work,lep_qwen_backend backend,
                           lep_qwen_profile *profile,unsigned layer_index);
#endif
