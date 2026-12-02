#include "lep/qwen06.h"
#include "lep/q8_avx2.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "tokens.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { TRACE_N=LEP_QW_LAYERS+1, TOP=10 };
typedef struct {float x[TRACE_N][LEP_QW_H];unsigned seen[TRACE_N];} trace;
static int capture(void *u,unsigned layer,const float *x,size_t count){
    trace *t=u;if(layer>=TRACE_N||count!=LEP_QW_H)return 0;
    memcpy(t->x[layer],x,count*sizeof(float));++t->seen[layer];return 1;
}
static int node_index(const char *name){
    if(!strcmp(name,"result_norm"))return LEP_QW_LAYERS;
    if(strncmp(name,"l_out-",6))return -1;
    char *end;long n=strtol(name+6,&end,10);
    return *end||n<0||n>=LEP_QW_LAYERS?-1:(int)n;
}
static bool upstream_trace(struct ggml_tensor *node,bool ask,void *u){
    int i=node_index(ggml_get_name(node));
    if(ask)return i>=0;
    if(i<0)return true;
    trace *t=u;
    if(node->type!=GGML_TYPE_F32||ggml_nelements(node)!=LEP_QW_H||!ggml_is_contiguous(node))return false;
    ggml_backend_tensor_get(node,t->x[i],0,LEP_QW_H*sizeof(float));
    ++t->seen[i];return true;
}
typedef struct {double max_abs,rmse,rel_l2,cosine;} metrics;
static int measure(const float *a,const float *b,size_t n,metrics *m){
    double aa=0,bb=0,ab=0,err=0,max=0;
    for(size_t i=0;i<n;++i){
        if(!isfinite(a[i])||!isfinite(b[i]))return 0;
        double x=a[i],y=b[i],d=x-y;aa+=x*x;bb+=y*y;ab+=x*y;err+=d*d;if(fabs(d)>max)max=fabs(d);
    }
    m->max_abs=max;m->rmse=sqrt(err/(double)n);m->rel_l2=sqrt(err)/fmax(sqrt(bb),1e-30);
    m->cosine=(aa>0&&bb>0)?ab/sqrt(aa*bb):(aa==bb?1:0);
    return 1;
}
static void top(const float *v,int ids[TOP]){
    for(unsigned k=0;k<TOP;++k)ids[k]=-1;
    for(int i=0;i<LEP_QW_VOCAB;++i)for(unsigned k=0;k<TOP;++k)
        if(ids[k]<0||v[i]>v[ids[k]]){
            for(unsigned j=TOP-1;j>k;--j)ids[j]=ids[j-1];
            ids[k]=i;break;
        }
}
static void ids_json(const int *a){
    putchar('[');for(unsigned i=0;i<TOP;++i){if(i)putchar(',');printf("%d",a[i]);}putchar(']');
}
int main(int argc,char **argv){
    if(argc!=2)return 2;
    if(!lep_cpu_avx2()||!__builtin_cpu_supports("fma")||!__builtin_cpu_supports("f16c"))return 77;
    char error[256];lep_qwen_model *m=lep_qwen_model_open(argv[1],error,sizeof error);
    if(!m){fprintf(stderr,"%s\n",error);return 1;}
    lep_qwen_context *c=lep_qwen_context_new(m,LEP_FORWARD_CONTEXT);
    float *logits=malloc(LEP_QW_VOCAB*sizeof(float));
    trace *own=calloc(1,sizeof *own),*ref=calloc(1,sizeof *ref);
    struct llama_model *um=NULL;struct llama_context *uc=NULL;struct llama_batch_ext *batch=NULL;
    int rc=1,gate=1;
    if(!c||!logits||!own||!ref)goto done;
    llama_backend_init();
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.use_extra_bufts=false;
    um=llama_model_load_from_file(argv[1],mp);
    if(!um||llama_vocab_n_tokens(llama_model_get_vocab(um))!=LEP_QW_VOCAB||
       llama_model_n_layer(um)!=LEP_QW_LAYERS||llama_model_rope_type(um)!=LLAMA_ROPE_TYPE_NEOX)goto done;
    struct llama_context_params cp=llama_context_default_params();
    cp.n_ctx=LEP_FORWARD_CONTEXT;cp.n_batch=1;cp.n_ubatch=1;cp.n_seq_max=1;
    cp.n_threads=1;cp.n_threads_batch=1;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;cp.offload_kqv=false;cp.op_offload=false;
    cp.cb_eval=upstream_trace;cp.cb_eval_user_data=ref;
    uc=llama_init_from_model(um,cp);if(!uc)goto done;
    batch=llama_batch_ext_init(uc);if(!batch)goto done;
    for(unsigned p=0;p<LEP_FORWARD_TOKENS;++p){
        memset(own->seen,0,sizeof own->seen);memset(ref->seen,0,sizeof ref->seen);
        if(!lep_qwen_step(c,lep_forward_tokens[p],logits,LEP_QW_VOCAB,capture,own))goto done;
        llama_batch_ext_clear(batch);
        int idx=llama_batch_ext_add_token(batch,0,(llama_token)lep_forward_tokens[p]);
        llama_pos pos=(llama_pos)p;
        if(idx<0||!llama_batch_ext_set_pos(batch,idx,&pos)||!llama_batch_ext_set_output_logits(batch,idx,true)||
           llama_process(uc,LLAMA_PROCESS_TYPE_DECODE,batch))goto done;
        const float *ul=llama_get_logits_ith(uc,-1);if(!ul)goto done;
        for(unsigned l=0;l<TRACE_N;++l){
            metrics v;
            if(own->seen[l]!=1||ref->seen[l]!=1){fprintf(stderr,"trace missing/duplicate at p=%u l=%u own=%u ref=%u\n",p,l,own->seen[l],ref->seen[l]);goto done;}
            if(!measure(own->x[l],ref->x[l],LEP_QW_H,&v))goto done;
            if(v.rel_l2>.03)gate=0;
            printf("{\"kind\":\"hidden\",\"position\":%u,\"layer\":%u,\"max_abs\":%.9g,\"rmse\":%.9g,\"relative_l2\":%.9g,\"cosine\":%.9g}\n",p,l,v.max_abs,v.rmse,v.rel_l2,v.cosine);
        }
        metrics v;if(!measure(logits,ul,LEP_QW_VOCAB,&v))goto done;
        int a[TOP],b[TOP],overlap=0;top(logits,a);top(ul,b);
        for(unsigned i=0;i<TOP;++i)for(unsigned j=0;j<TOP;++j)if(a[i]==b[j])++overlap;
        int pass=v.rmse<=.15&&v.max_abs<=.75&&a[0]==b[0]&&overlap>=8;
        if(!pass)gate=0;
        printf("{\"kind\":\"logits\",\"position\":%u,\"token\":%u,\"max_abs\":%.9g,\"rmse\":%.9g,\"relative_l2\":%.9g,\"cosine\":%.9g,\"top1_equal\":%s,\"top10_overlap\":%d,\"gate\":%s,\"reference_top10\":",p,lep_forward_tokens[p],v.max_abs,v.rmse,v.rel_l2,v.cosine,a[0]==b[0]?"true":"false",overlap,pass?"true":"false");
        ids_json(b);fputs(",\"candidate_top10\":",stdout);ids_json(a);puts("}");fflush(stdout);
    }
    printf("{\"kind\":\"gate\",\"pass\":%s}\n",gate?"true":"false");
    rc=gate?0:4;
done:
    if(batch)llama_batch_ext_free(batch);
    if(uc)llama_free(uc);
    if(um)llama_model_free(um);
    llama_backend_free();
    free(own);free(ref);free(logits);lep_qwen_context_free(c);lep_qwen_model_close(m);
    return rc;
}
