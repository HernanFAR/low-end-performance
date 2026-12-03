#include "lep/qwen06.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "../r001/tokens.h"
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { STAGES=10, POSITIONS=2, NMAX=LEP_QW_Q };
static const char *names[STAGES]={
    "attn_norm","Vcur","Qcur_normed","Kcur_normed","Qcur","Kcur",
    "ffn_inp","ffn_norm","ffn_out","l_out"
};
static const size_t dims[STAGES]={
    LEP_QW_H,LEP_QW_H,LEP_QW_Q,LEP_QW_H,LEP_QW_Q,LEP_QW_H,
    LEP_QW_H,LEP_QW_H,LEP_QW_H,LEP_QW_H
};
typedef struct { float x[STAGES][NMAX]; unsigned seen[STAGES], repeated[STAGES]; } stage_capture;
static int lookup(const char *stage) {
    for(int i=0;i<STAGES;++i)if(!strcmp(stage,names[i]))return i;
    return -1;
}
static int own_trace(void *user,unsigned layer,const char *stage,const float *x,size_t count) {
    if(layer!=0)return 1;
    int i=lookup(stage);
    if(i<0)return 1;
    stage_capture *r=user;
    if(count!=dims[i]||r->seen[i])return 0;
    memcpy(r->x[i],x,count*sizeof(float));
    r->seen[i]++;
    return 1;
}
static int upstream_index(const char *name) {
    for(int i=0;i<STAGES;++i){
        char needle[64];
        (void)snprintf(needle,sizeof needle,"%s-0",names[i]);
        if(!strcmp(name,needle))return i;
    }
    return -1;
}
static bool upstream_trace(struct ggml_tensor *node,bool ask,void *u) {
    int i=upstream_index(ggml_get_name(node));
    if(ask)return i>=0;
    if(i<0)return true;
    stage_capture *r=u;
    /* The pinned scheduler may invoke a callback more than once for the same
       named tensor. Preserve the first observed value and count repetitions. */
    if(r->seen[i]){++r->repeated[i];return true;}
    if(node->type!=GGML_TYPE_F32||ggml_nelements(node)!=(int64_t)dims[i]||
       !ggml_is_contiguous(node)){
        fprintf(stderr,"unsupported upstream stage=%s type=%d elements=%lld contiguous=%d seen=%u\n",
           ggml_get_name(node),(int)node->type,(long long)ggml_nelements(node),
           ggml_is_contiguous(node),r->seen[i]);
        return false;
    }
    ggml_backend_tensor_get(node,r->x[i],0,dims[i]*sizeof(float));
    r->seen[i]++;
    return true;
}
static int report(const float *candidate,const float *reference,size_t n,
                  double *max_abs,double *rmse,double *rel_l2,double *cosine,size_t *diff_count) {
    double a2=0,b2=0,ab=0,error2=0,mx=0;
    size_t diff=0;
    for(size_t i=0;i<n;++i){
        if(!isfinite(candidate[i])||!isfinite(reference[i]))return 0;
        double a=candidate[i],b=reference[i],e=a-b;
        a2+=a*a;b2+=b*b;ab+=a*b;error2+=e*e;
        if(fabs(e)>mx)mx=fabs(e);
        if(memcmp(&candidate[i],&reference[i],sizeof(float))!=0)++diff;
    }
    *max_abs=mx;*rmse=sqrt(error2/(double)n);
    *rel_l2=sqrt(error2)/fmax(sqrt(b2),1e-30);
    *cosine=(a2>0&&b2>0)?ab/sqrt(a2*b2):(a2==b2?1:0);
    *diff_count=diff;
    return 1;
}
int main(int argc,char **argv) {
    if(argc!=2)return 2;
    char error[256];
    lep_qwen_model *m=lep_qwen_model_open(argv[1],error,sizeof error);
    if(!m){fprintf(stderr,"%s\n",error);return 1;}
    lep_qwen_context *c=lep_qwen_context_new(m,LEP_FORWARD_CONTEXT);
    stage_capture *own=calloc(1,sizeof *own),*ref=calloc(1,sizeof *ref);
    struct llama_model *um=NULL;
    struct llama_context *uc=NULL;
    struct llama_batch_ext *batch=NULL;
    int rc=1;
    if(!c||!own||!ref)goto done;
    lep_qwen_context_set_stage_trace(c,own_trace,own);
    llama_backend_init();
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.use_extra_bufts=false;
    um=llama_model_load_from_file(argv[1],mp);
    if(!um||llama_vocab_n_tokens(llama_model_get_vocab(um))!=LEP_QW_VOCAB||
       llama_model_n_layer(um)!=LEP_QW_LAYERS)goto done;
    struct llama_context_params cp=llama_context_default_params();
    cp.n_ctx=LEP_FORWARD_CONTEXT;cp.n_batch=1;cp.n_ubatch=1;cp.n_seq_max=1;
    cp.n_threads=1;cp.n_threads_batch=1;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;cp.offload_kqv=false;cp.op_offload=false;
    cp.cb_eval=upstream_trace;cp.cb_eval_user_data=ref;
    uc=llama_init_from_model(um,cp);if(!uc)goto done;
    batch=llama_batch_ext_init(uc);if(!batch)goto done;
    for(unsigned pos=0;pos<POSITIONS;++pos){
        memset(own->seen,0,sizeof own->seen);
        memset(ref->seen,0,sizeof ref->seen);
        if(!lep_qwen_step(c,lep_forward_tokens[pos],NULL,0,NULL,NULL))goto done;
        llama_batch_ext_clear(batch);
        int idx=llama_batch_ext_add_token(batch,0,(llama_token)lep_forward_tokens[pos]);
        llama_pos ggpos=(llama_pos)pos;
        if(idx<0||!llama_batch_ext_set_pos(batch,idx,&ggpos)||
           !llama_batch_ext_set_output_logits(batch,idx,true)||
           llama_process(uc,LLAMA_PROCESS_TYPE_DECODE,batch))goto done;
        for(int stage=0;stage<STAGES;++stage){
            double max_abs,rmse,rel_l2,cosine;
            size_t n_diff;
            if(own->seen[stage]!=1||ref->seen[stage]!=1){
                fprintf(stderr,"stage not observed pos=%u stage=%s own=%u ref=%u\n",
                        pos,names[stage],own->seen[stage],ref->seen[stage]);
                goto done;
            }
            if(!report(own->x[stage],ref->x[stage],dims[stage],
                       &max_abs,&rmse,&rel_l2,&cosine,&n_diff))goto done;
            printf("{\"kind\":\"stage\",\"position\":%u,\"token\":%u,\"layer\":0,\"stage\":\"%s\",\"size\":%zu,\"max_abs\":%.17g,\"rmse\":%.17g,\"relative_l2\":%.17g,\"cosine\":%.17g,\"bitwise_different\":%zu,\"upstream_duplicate_callbacks\":%u}\n",
                    pos,lep_forward_tokens[pos],names[stage],dims[stage],
                    max_abs,rmse,rel_l2,cosine,n_diff,ref->repeated[stage]);
            fflush(stdout);
        }
    }
    rc=0;
done:
    if(batch)llama_batch_ext_free(batch);
    if(uc)llama_free(uc);
    if(um)llama_model_free(um);
    llama_backend_free();
    free(own);free(ref);lep_qwen_context_free(c);lep_qwen_model_close(m);
    return rc;
}
