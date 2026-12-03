#if !defined(_WIN32)
#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L
#endif
#include "lep/qwen06.h"
#include "lep/qwen_profile.h"
#include "lep/q8_quant.h"
#if defined(LEP_QW_AVX2)
#include "lep/matvec_avx2.h"
#include "lep/q8_avx2.h"
#endif
#if defined(LEP_QW_F16C)
#include "lep/matvec_f16c.h"
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

struct lep_qwen_model{
    const uint8_t *map;
    size_t map_bytes;
    lep_matrix embedding,output;
    float output_norm[LEP_QW_H];
    lep_qwen_layer layers[LEP_QW_LAYERS];
};
struct lep_qwen_context{
    const lep_qwen_model *model;
    size_t capacity,pos;
    lep_qwen_backend backend;
    uint16_t *k,*v;
    float h[LEP_QW_H];
    lep_qwen_workspace work;
};
/* Timer r001: monotonic per-platform clock, never invoked on the legacy path. */
static double lep_profile_clock(void){
#ifdef _WIN32
    LARGE_INTEGER tick,freq;
    if(!QueryPerformanceCounter(&tick)||!QueryPerformanceFrequency(&freq)||freq.QuadPart<=0)return -1.0;
    return (double)tick.QuadPart/(double)freq.QuadPart;
#else
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t)!=0)return -1.0;
    return (double)t.tv_sec+1e-9*(double)t.tv_nsec;
#endif
}
static int lep_profile_record(lep_qwen_profile *p,unsigned layer,unsigned stage,double begin){
    double elapsed=lep_profile_clock()-begin;
    if(begin<0||!isfinite(elapsed)||elapsed<0.0||stage>=LEP_P_STAGES)return 0;
    p->stage_seconds[stage]+=elapsed;
    p->stage_events[stage]++;
    if(layer<LEP_QW_LAYERS)p->layer_seconds[layer][stage]+=elapsed;
    return 1;
}
static double profile_start(const lep_qwen_profile *p){return p?lep_profile_clock():0.0;}
static const char *const profile_stage_names[]={
    "embedding","attention_norm","attn_q","attn_k","attn_v",
    "qk_norms","rope","kv_append","gqa","attn_output","attn_residual",
    "ffn_norm","ffn_gate","ffn_up","swiglu","ffn_down","ffn_residual",
    "final_norm","lm_head"
};
const char *lep_qwen_profile_stage_name(unsigned stage){
    return stage<LEP_P_STAGES?profile_stage_names[stage]:NULL;
}
#define RECORD(ID) do { if(profile&&!lep_profile_record(profile,layer_index,ID,begin))return 0; }while(0)
#define TIMED(ID,OP) do { double begin=profile_start(profile); if(!(OP))return 0; RECORD(ID); }while(0)

static int shape(const lep_matrix *m,size_t rows,size_t cols){
    return m->rows==rows&&m->cols==cols&&lep_matrix_valid(m);
}
int lep_qwen_backend_available(lep_qwen_backend backend){
    if(backend==LEP_QWEN_SCALAR)return 1;
#if defined(LEP_QW_AVX2)
    if(backend==LEP_QWEN_AVX2)return lep_cpu_avx2();
#endif
#if defined(LEP_QW_F16C)
    if(backend==LEP_QWEN_AVX2_F16C)return lep_cpu_f16c();
#endif
    return 0;
}
static int project(const lep_matrix *m,const float *x,float *y,lep_qwen_workspace *w,lep_qwen_backend backend){
    if(backend==LEP_QWEN_SCALAR)return lep_matvec(m,x,y,w->scratch,sizeof w->scratch);
#if defined(LEP_QW_AVX2)
    if(backend==LEP_QWEN_AVX2)return lep_matvec_avx2(m,x,y,w->scratch,sizeof w->scratch);
#endif
#if defined(LEP_QW_F16C)
    if(backend==LEP_QWEN_AVX2_F16C)
        return m->type==LEP_GGUF_F16?
            lep_matvec_f16c(m,x,y,w->scratch,sizeof w->scratch):
            lep_matvec_avx2(m,x,y,w->scratch,sizeof w->scratch);
#endif
    return 0;
}
int lep_qwen_layer_step_backend_profiled(const lep_qwen_layer *l,float h[LEP_QW_H],
                        uint16_t *ck,uint16_t *cv,size_t cap,size_t pos,lep_qwen_workspace *w,
                        lep_qwen_backend backend,lep_qwen_profile *profile,unsigned layer_index){
    if((profile&&layer_index>=LEP_QW_LAYERS)||!lep_qwen_backend_available(backend)||
       !l||!h||!ck||!cv||!w||!w->scores||!cap||cap>LEP_QW_MAX_CTX||
       pos>=cap||w->scores_count<pos+1||
       !shape(&l->q,LEP_QW_Q,LEP_QW_H)||!shape(&l->k,LEP_QW_H,LEP_QW_H)||
       !shape(&l->v,LEP_QW_H,LEP_QW_H)||!shape(&l->o,LEP_QW_H,LEP_QW_Q)||
       !shape(&l->gate,LEP_QW_FF,LEP_QW_H)||!shape(&l->up,LEP_QW_FF,LEP_QW_H)||
       !shape(&l->down,LEP_QW_H,LEP_QW_FF))return 0;
    TIMED(LEP_P_ATTN_NORM,lep_rmsnorm(h,l->attn_norm,LEP_QW_H,1e-6f,w->norm));
    TIMED(LEP_P_Q,project(&l->q,w->norm,w->q,w,backend));
    TIMED(LEP_P_K,project(&l->k,w->norm,w->k,w,backend));
    TIMED(LEP_P_V,project(&l->v,w->norm,w->v,w,backend));
    {
        double begin=profile_start(profile);
        for(unsigned j=0;j<LEP_QW_QH;++j)
            if(!lep_rmsnorm(w->q+j*LEP_QW_D,l->q_norm,LEP_QW_D,1e-6f,w->q+j*LEP_QW_D))return 0;
        for(unsigned j=0;j<LEP_QW_KVH;++j)
            if(!lep_rmsnorm(w->k+j*LEP_QW_D,l->k_norm,LEP_QW_D,1e-6f,w->k+j*LEP_QW_D))return 0;
        RECORD(LEP_P_QK_NORM);
    }
    {
        double begin=profile_start(profile);
        if(!lep_rope_neox(w->q,LEP_QW_QH,LEP_QW_D,(uint32_t)pos,1000000.0f)||
           !lep_rope_neox(w->k,LEP_QW_KVH,LEP_QW_D,(uint32_t)pos,1000000.0f))return 0;
        RECORD(LEP_P_ROPE);
    }
    {
        double begin=profile_start(profile);
        for(unsigned j=0;j<LEP_QW_H;++j){
            uint16_t k=lep_f32_to_half(w->k[j]),v=lep_f32_to_half(w->v[j]);
            if((k&0x7c00u)==0x7c00u||(v&0x7c00u)==0x7c00u)return 0;
            ck[pos*LEP_QW_H+j]=k;cv[pos*LEP_QW_H+j]=v;
        }
        RECORD(LEP_P_KV);
    }
    TIMED(LEP_P_GQA,lep_gqa(w->q,ck,cv,pos+1,LEP_QW_QH,LEP_QW_KVH,LEP_QW_D,1,w->att,w->scores,w->scores_count));
    TIMED(LEP_P_O,project(&l->o,w->att,w->proj,w,backend));
    {
        double begin=profile_start(profile);
        for(unsigned i=0;i<LEP_QW_H;++i)h[i]+=w->proj[i];
        RECORD(LEP_P_ATTN_RESIDUAL);
    }
    TIMED(LEP_P_FFN_NORM,lep_rmsnorm(h,l->ffn_norm,LEP_QW_H,1e-6f,w->norm));
    TIMED(LEP_P_GATE,project(&l->gate,w->norm,w->gate,w,backend));
    TIMED(LEP_P_UP,project(&l->up,w->norm,w->up,w,backend));
    TIMED(LEP_P_SWIGLU,lep_swiglu(w->gate,w->up,LEP_QW_FF,w->gate));
    TIMED(LEP_P_DOWN,project(&l->down,w->gate,w->proj,w,backend));
    {
        double begin=profile_start(profile);
        for(unsigned i=0;i<LEP_QW_H;++i){h[i]+=w->proj[i];if(!isfinite(h[i]))return 0;}
        RECORD(LEP_P_FFN_RESIDUAL);
    }
    return 1;
}
int lep_qwen_layer_step_backend(const lep_qwen_layer *l,float h[LEP_QW_H],
                        uint16_t *ck,uint16_t *cv,size_t cap,size_t pos,lep_qwen_workspace *w,
                        lep_qwen_backend backend){
    return lep_qwen_layer_step_backend_profiled(l,h,ck,cv,cap,pos,w,backend,NULL,0);
}
int lep_qwen_layer_step(const lep_qwen_layer *l,float h[LEP_QW_H],
                        uint16_t *ck,uint16_t *cv,size_t cap,size_t pos,lep_qwen_workspace *w){
    return lep_qwen_layer_step_backend(l,h,ck,cv,cap,pos,w,LEP_QWEN_SCALAR);
}
static FILE *open_file(const char *path){
#ifdef _MSC_VER
    FILE *f=NULL;if(fopen_s(&f,path,"rb")!=0)return NULL;return f;
#else
    return fopen(path,"rb");
#endif
}
static const uint8_t *map_file(FILE *f,size_t len){
#ifdef _WIN32
    intptr_t raw=_get_osfhandle(_fileno(f));if(raw==-1)return NULL;
    HANDLE h=CreateFileMappingA((HANDLE)raw,NULL,PAGE_READONLY,0,0,NULL);
    if(!h)return NULL;
    const uint8_t *p=(const uint8_t *)MapViewOfFile(h,FILE_MAP_READ,0,0,len);
    CloseHandle(h);return p;
#else
    void *p=mmap(NULL,len,PROT_READ,MAP_PRIVATE,fileno(f),0);
    return p==MAP_FAILED?NULL:(const uint8_t *)p;
#endif
}
void lep_qwen_model_close(lep_qwen_model *m){
    if(!m)return;
    if(m->map){
#ifdef _WIN32
        UnmapViewOfFile(m->map);
#else
        (void)munmap((void *)m->map,m->map_bytes);
#endif
    }
    free(m);
}
static int view(const lep_qwen_model *m,const lep_gguf_inventory *inv,const char *name,lep_matrix *out){
    const lep_gguf_tensor *t=lep_gguf_find(inv,name);
    if(!t||t->rank<1||t->rank>2||t->bytes>SIZE_MAX||t->dims[0]>SIZE_MAX||
       (t->rank==2&&t->dims[1]>SIZE_MAX)||inv->data_offset>m->map_bytes||
       t->offset>m->map_bytes-inv->data_offset||t->bytes>m->map_bytes-inv->data_offset-t->offset)return 0;
    *out=(lep_matrix){m->map+(size_t)(inv->data_offset+t->offset),(size_t)t->bytes,
        t->rank==2?(size_t)t->dims[1]:1,(size_t)t->dims[0],t->type};
    return lep_matrix_valid(out);
}
static int norm(const lep_qwen_model *m,const lep_gguf_inventory *inv,const char *name,float *out,size_t len){
    lep_matrix x;
    return view(m,inv,name,&x)&&x.type==LEP_GGUF_F32&&x.rows==1&&x.cols==len&&lep_matrix_row(&x,0,out);
}
static int layer_load(const lep_qwen_model *m,const lep_gguf_inventory *inv,unsigned i,lep_qwen_layer *l){
    const char *names[]={"attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight","ffn_gate.weight","ffn_up.weight","ffn_down.weight"};
    lep_matrix *views[]={&l->q,&l->k,&l->v,&l->o,&l->gate,&l->up,&l->down};
    char name[128];
    for(unsigned j=0;j<7;++j){(void)snprintf(name,sizeof name,"blk.%u.%s",i,names[j]);if(!view(m,inv,name,views[j]))return 0;}
    const char *ns[]={"attn_norm.weight","ffn_norm.weight","attn_q_norm.weight","attn_k_norm.weight"};
    float *dst[]={l->attn_norm,l->ffn_norm,l->q_norm,l->k_norm};
    for(unsigned j=0;j<4;++j){(void)snprintf(name,sizeof name,"blk.%u.%s",i,ns[j]);if(!norm(m,inv,name,dst[j],j<2?LEP_QW_H:LEP_QW_D))return 0;}
    return 1;
}
lep_qwen_model *lep_qwen_model_open(const char *path,char *error,size_t error_cap){
    if(error&&error_cap)error[0]=0;
    if(!path)return NULL;
    FILE *f=open_file(path);lep_gguf_inventory inv={0};lep_qwen_model *m=NULL;
    if(!f){if(error&&error_cap)(void)snprintf(error,error_cap,"cannot open model");return NULL;}
    if(!lep_gguf_read(f,&inv,error,error_cap)||!lep_qwen06_validate(&inv,error,error_cap))goto done;
    if(inv.file_size>SIZE_MAX||!inv.file_size)goto done;
    m=calloc(1,sizeof *m);if(!m)goto done;
    m->map_bytes=(size_t)inv.file_size;m->map=map_file(f,m->map_bytes);
    if(!m->map||!view(m,&inv,"token_embd.weight",&m->embedding)||
       !view(m,&inv,"output.weight",&m->output)||!norm(m,&inv,"output_norm.weight",m->output_norm,LEP_QW_H))goto fail;
    for(unsigned i=0;i<LEP_QW_LAYERS;++i)if(!layer_load(m,&inv,i,&m->layers[i]))goto fail;
    goto done;
fail:
    lep_qwen_model_close(m);m=NULL;
done:
    if(!m&&error&&error_cap&&!error[0])(void)snprintf(error,error_cap,"mapping or tensor view failed");
    lep_gguf_free(&inv);fclose(f);return m;
}
lep_qwen_context *lep_qwen_context_new_backend(const lep_qwen_model *m,size_t cap,lep_qwen_backend backend){
    if(!lep_qwen_backend_available(backend)||!m||!cap||cap>LEP_QW_MAX_CTX||cap>SIZE_MAX/(LEP_QW_LAYERS*LEP_QW_H*sizeof(uint16_t)))return NULL;
    lep_qwen_context *c=calloc(1,sizeof *c);if(!c)return NULL;
    size_t n=cap*LEP_QW_LAYERS*LEP_QW_H;
    c->model=m;c->backend=backend;c->capacity=cap;c->k=malloc(n*sizeof(uint16_t));c->v=malloc(n*sizeof(uint16_t));
    c->work.scores=malloc(cap*sizeof(float));c->work.scores_count=cap;
    if(!c->k||!c->v||!c->work.scores){lep_qwen_context_free(c);return NULL;}
    return c;
}
lep_qwen_context *lep_qwen_context_new(const lep_qwen_model *m,size_t cap){
    return lep_qwen_context_new_backend(m,cap,LEP_QWEN_SCALAR);
}
void lep_qwen_context_free(lep_qwen_context *c){if(c){free(c->k);free(c->v);free(c->work.scores);free(c);}}
void lep_qwen_context_reset(lep_qwen_context *c){if(c)c->pos=0;}
size_t lep_qwen_position(const lep_qwen_context *c){return c?c->pos:0;}
static int lep_qwen_step_impl(lep_qwen_context *c,uint32_t token,float *logits,size_t count,
                              lep_qwen_trace trace,void *user,lep_qwen_profile *profile){
    if(!c||token>=LEP_QW_VOCAB||c->pos>=c->capacity||(logits&&count<LEP_QW_VOCAB)||(!logits&&count))return 0;
    double total_start=profile_start(profile);
    const lep_qwen_model *m=c->model;
    {
        double begin=profile_start(profile);
        if(!lep_matrix_row(&m->embedding,token,c->h))return 0;
        if(profile&&!lep_profile_record(profile,LEP_QW_LAYERS,LEP_P_EMBED,begin))return 0;
    }
    for(unsigned i=0;i<LEP_QW_LAYERS;++i){
        size_t off=(size_t)i*c->capacity*LEP_QW_H;
        if(!lep_qwen_layer_step_backend_profiled(&m->layers[i],c->h,c->k+off,c->v+off,
                c->capacity,c->pos,&c->work,c->backend,profile,i))return 0;
        if(trace&&!trace(user,i,c->h,LEP_QW_H))return 0;
    }
    {
        double begin=profile_start(profile);
        if(!lep_rmsnorm(c->h,m->output_norm,LEP_QW_H,1e-6f,c->h))return 0;
        if(profile&&!lep_profile_record(profile,LEP_QW_LAYERS,LEP_P_FINAL_NORM,begin))return 0;
    }
    if(trace&&!trace(user,LEP_QW_LAYERS,c->h,LEP_QW_H))return 0;
    if(logits){
        double begin=profile_start(profile);
        if(!project(&m->output,c->h,logits,&c->work,c->backend))return 0;
        if(profile&&!lep_profile_record(profile,LEP_QW_LAYERS,LEP_P_HEAD,begin))return 0;
    }
    ++c->pos;
    if(profile){
        double total=lep_profile_clock()-total_start;
        if(total_start<0||!isfinite(total)||total<0)return 0;
        profile->total_seconds+=total;
        profile->steps++;
    }
    return 1;
}
int lep_qwen_step(lep_qwen_context *c,uint32_t token,float *logits,size_t count,lep_qwen_trace trace,void *user){
    return lep_qwen_step_impl(c,token,logits,count,trace,user,NULL);
}
int lep_qwen_step_profiled(lep_qwen_context *c,uint32_t token,float *logits,size_t count,
                           lep_qwen_profile *profile){
    return profile&&lep_qwen_step_impl(c,token,logits,count,NULL,NULL,profile);
}
