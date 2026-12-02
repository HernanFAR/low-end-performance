#define _POSIX_C_SOURCE 200809L
#include "lep/transformer.h"
#include "lep/q8_quant.h"
#include "lep/fixture.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
static double now(void){
#ifdef _WIN32
    LARGE_INTEGER t,f;if(!QueryPerformanceCounter(&t)||!QueryPerformanceFrequency(&f))abort();
    return (double)t.QuadPart/(double)f.QuadPart;
#else
    struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))abort();
    return (double)t.tv_sec+(double)t.tv_nsec*1e-9;
#endif
}
enum {H=1024,FF=3072,ROWS=512,HD=128,Q=16,KV=8,MAXPOS=512,REPS=5};
typedef struct{
    lep_matrix m;
    uint8_t *weights,*qwork;
    float *input,*gamma,*gate,*up,*output,*rot,*scores;
    uint16_t *key,*value;
} workload;
static float value(uint32_t *s){return (float)((int)(lep_random(s)%2049u)-1024)/1024.0f;}
static int execute(workload *w,unsigned k,unsigned iteration,double *out){
    size_t n=0;
    switch(k){
        case 0:if(!lep_matvec(&w->m,w->input,w->output,w->qwork,H/32*34))return 0;n=ROWS;break;
        case 1:if(!lep_rmsnorm(w->input,w->gamma,H,1e-6f,w->output))return 0;n=H;break;
        case 2:
            memcpy(w->rot,w->input,HD*sizeof(float));
            if(!lep_rope_neox(w->rot,1,HD,17,1000000))return 0;
            *out=w->rot[iteration%HD];return isfinite(*out);
        case 3:if(!lep_softmax(w->input,512,w->output))return 0;n=512;break;
        case 4:if(!lep_swiglu(w->gate,w->up,FF,w->output))return 0;n=FF;break;
        case 5:case 6:
            if(!lep_gqa(w->input,w->key,w->value,k==5?128:512,Q,KV,HD,1,w->output,w->scores,MAXPOS))return 0;
            n=Q*HD;break;
        default:return 0;
    }
    *out=w->output[iteration%n];return isfinite(*out);
}
static int measure(workload *w,unsigned k){
    static const char *names[]={"matvec-q8-512x1024","rmsnorm-1024","rope-neox-128","softmax-512","swiglu-3072","gqa-128","gqa-512"};
    static const unsigned counts[]={64,2048,1024,2048,512,4,2};
    unsigned count=counts[k];
    for(unsigned j=0;j<2;++j){double z;if(!execute(w,k,j,&z))return 0;}
    for(unsigned sample=0;sample<REPS;++sample){
        double checksum=0,start=now();
        for(unsigned i=0;i<count;++i){double z;if(!execute(w,k,i,&z))return 0;checksum+=z;}
        double elapsed=now()-start;
        if(!isfinite(checksum)||elapsed<=0)return 0;
        printf("{\"operator\":\"%s\",\"sample\":%u,\"iterations\":%u,\"seconds\":%.17g,\"checksum\":%.17g}\n",names[k],sample,count,elapsed,checksum);
        fflush(stdout);
    }
    return 1;
}
int main(void){
    workload w={0};int rc=1;
    size_t bytes=ROWS*(H/32)*34,cache=MAXPOS*KV*HD;
    w.weights=malloc(bytes);w.qwork=malloc(H/32*34);
    w.input=malloc(FF*sizeof(float));w.gamma=malloc(H*sizeof(float));w.gate=malloc(FF*sizeof(float));
    w.up=malloc(FF*sizeof(float));w.output=malloc(FF*sizeof(float));w.rot=malloc(HD*sizeof(float));
    w.scores=malloc(MAXPOS*sizeof(float));w.key=malloc(cache*sizeof(uint16_t));w.value=malloc(cache*sizeof(uint16_t));
    if(!w.weights||!w.qwork||!w.input||!w.gamma||!w.gate||!w.up||!w.output||!w.rot||!w.scores||!w.key||!w.value)goto done;
    w.m=(lep_matrix){w.weights,bytes,ROWS,H,LEP_GGUF_Q8_0};
    uint32_t s=UINT32_C(0x76dd381b);
    lep_fixture(w.weights,ROWS*(H/32),&s);
    for(size_t i=0;i<FF;++i){w.input[i]=value(&s);w.gate[i]=value(&s);w.up[i]=value(&s);}
    for(size_t i=0;i<H;++i)w.gamma[i]=value(&s);
    for(size_t i=0;i<cache;++i){w.key[i]=lep_f32_to_half(value(&s));w.value[i]=lep_f32_to_half(value(&s));}
    for(unsigned k=0;k<7;++k)if(!measure(&w,k))goto done;
    rc=0;
done:
    free(w.weights);free(w.qwork);free(w.input);free(w.gamma);free(w.gate);free(w.up);free(w.output);free(w.rot);
    free(w.scores);free(w.key);free(w.value);return rc;
}
