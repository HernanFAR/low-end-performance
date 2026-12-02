#include "lep/gguf.h"
#include <string.h>

static int invalid(char *error,size_t cap,const char *reason,const char *detail) {
    if(error&&cap)(void)snprintf(error,cap,"%s: %s",reason,detail);
    return 0;
}
static int expect(const lep_gguf_inventory *inv,const char *name,uint32_t type,uint64_t n0,uint64_t n1,char *error,size_t cap) {
    const lep_gguf_tensor *t=lep_gguf_find(inv,name);
    uint32_t rank=n1?2u:1u;
    if(!t||t->type!=type||t->rank!=rank||t->dims[0]!=n0||(n1&&t->dims[1]!=n1))
        return invalid(error,cap,"missing/wrong tensor",name);
    return 1;
}
int lep_qwen06_validate(const lep_gguf_inventory *inv,char *error,size_t cap) {
    static const uint64_t values[]={1024,28,16,8,128,128,3072,40960,751632384,0x49742400,0x358637bd};
    if(error&&cap)error[0]=0;
    if(!inv||strcmp(inv->architecture,"qwen3")||!inv->has_file_type||
       (inv->file_type!=1&&inv->file_type!=7)||inv->tensor_count!=311)
        return invalid(error,cap,"not expected artifact","qwen3-0.6b Q8_0/F16, 311 tensors");
    /* Ollama synthesizes general.parameter_count from the tensor table.
       Validate derived count independently and validate serialized count if present. */
    if(inv->parameter_count_derived!=values[LEP_QWEN_PARAM_COUNT])
        return invalid(error,cap,"unexpected derived parameter count","qwen3");
    for(unsigned i=0;i<LEP_QWEN_FIELDS;++i) {
        uint32_t bit=UINT32_C(1)<<i;
        if(!(inv->fields_present&bit)) {
            if(i==LEP_QWEN_PARAM_COUNT)continue;
            return invalid(error,cap,"missing required model metadata",lep_qwen_field_name(i));
        }
        if(inv->fields[i]!=values[i])return invalid(error,cap,"unexpected model metadata",lep_qwen_field_name(i));
    }
    const uint32_t matrix=inv->file_type==7?LEP_GGUF_Q8_0:LEP_GGUF_F16;
    if(!expect(inv,"token_embd.weight",matrix,1024,151936,error,cap)||
       !expect(inv,"output.weight",matrix,1024,151936,error,cap)||
       !expect(inv,"output_norm.weight",LEP_GGUF_F32,1024,0,error,cap))return 0;
    for(unsigned i=0;i<28;++i) {
        struct spec {const char *suffix;uint32_t type;uint64_t n0,n1;};
        const struct spec s[]={
            {"attn_q.weight",matrix,1024,2048},{"attn_k.weight",matrix,1024,1024},
            {"attn_v.weight",LEP_GGUF_F16,1024,1024},{"attn_output.weight",matrix,2048,1024},
            {"ffn_gate.weight",matrix,1024,3072},{"ffn_up.weight",matrix,1024,3072},
            {"ffn_down.weight",matrix,3072,1024},{"attn_norm.weight",LEP_GGUF_F32,1024,0},
            {"ffn_norm.weight",LEP_GGUF_F32,1024,0},{"attn_q_norm.weight",LEP_GGUF_F32,128,0},
            {"attn_k_norm.weight",LEP_GGUF_F32,128,0}
        };
        for(size_t j=0;j<sizeof s/sizeof s[0];++j) {
            char name[LEP_GGUF_NAME_CAP];
            (void)snprintf(name,sizeof name,"blk.%u.%s",i,s[j].suffix);
            if(!expect(inv,name,s[j].type,s[j].n0,s[j].n1,error,cap))return 0;
        }
    }
    return 1;
}
