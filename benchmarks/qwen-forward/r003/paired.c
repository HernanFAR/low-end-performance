#define _POSIX_C_SOURCE 200809L
#include "lep/qwen06.h"
#include "../r001/tokens.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
enum { PAIRS=5, BACKENDS=2 };
typedef struct {uint64_t fingerprint;double checksum,seconds;} observation;
static double now(void){
#ifdef _WIN32
    LARGE_INTEGER t,f;if(!QueryPerformanceCounter(&t)||!QueryPerformanceFrequency(&f))abort();
    return (double)t.QuadPart/(double)f.QuadPart;
#else
    struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))abort();
    return (double)t.tv_sec+(double)t.tv_nsec*1e-9;
#endif
}
static uint64_t fingerprint(const float *x){
    uint64_t s=UINT64_C(14695981039346656037);
    const unsigned char *b=(const unsigned char *)x;
    for(size_t i=0;i<LEP_QW_VOCAB*sizeof(float);++i){s^=b[i];s*=UINT64_C(1099511628211);}
    return s;
}
int main(int argc,char **argv){
    if(argc!=2)return 2;
    if(!lep_qwen_backend_available(LEP_QWEN_AVX2_F16C)){fprintf(stderr,"AVX2 unavailable\n");return 77;}
    char error[256];
    lep_qwen_model *m=lep_qwen_model_open(argv[1],error,sizeof error);
    if(!m){fprintf(stderr,"%s\n",error);return 1;}
    lep_qwen_context *ctx[BACKENDS]={0};
    float *logits=malloc(LEP_QW_VOCAB*sizeof(float));
    int rc=1;
    ctx[0]=lep_qwen_context_new_backend(m,LEP_FORWARD_CONTEXT,LEP_QWEN_AVX2);
    ctx[1]=lep_qwen_context_new_backend(m,LEP_FORWARD_CONTEXT,LEP_QWEN_AVX2_F16C);
    if(!ctx[0]||!ctx[1]||!logits)goto done;
    for(int pair=-1;pair<PAIRS;++pair){
        observation result[BACKENDS][LEP_FORWARD_TOKENS]={0};
        for(int step=0;step<BACKENDS;++step){
            int mode=(pair<0||pair%2==0)?step:1-step;
            lep_qwen_context_reset(ctx[mode]);
            for(unsigned p=0;p<LEP_FORWARD_TOKENS;++p){
                double begin=now();
                if(!lep_qwen_step(ctx[mode],lep_forward_tokens[p],logits,LEP_QW_VOCAB,NULL,NULL))goto done;
                double elapsed=now()-begin,sum=0;
                if(elapsed<=0||!isfinite(elapsed)||lep_qwen_position(ctx[mode])!=p+1)goto done;
                for(size_t j=0;j<LEP_QW_VOCAB;++j){
                    if(!isfinite(logits[j]))goto done;
                    sum+=(double)logits[j];
                }
                uint64_t digest=fingerprint(logits);
                if(pair>=0){
                    result[mode][p]=(observation){digest,sum,elapsed};
                    printf("{\"kind\":\"sample\",\"pair\":%d,\"mode\":\"%s\",\"position\":%u,\"token\":%u,\"seconds\":%.17g,\"checksum\":%.17g,\"logits_fnv64\":\"%016llx\"}\n",
                           pair,mode?"avx2_f16c":"avx2",p,lep_forward_tokens[p],elapsed,sum,(unsigned long long)digest);
                    fflush(stdout);
                }
            }
        }
        if(pair>=0){
            for(unsigned p=0;p<LEP_FORWARD_TOKENS;++p){
                if(result[0][p].fingerprint!=result[1][p].fingerprint||
                   result[0][p].checksum!=result[1][p].checksum){
                    fprintf(stderr,"bitwise V0002/V0003 logits divergence pair=%d position=%u\n",pair,p);
                    rc=4;goto done;
                }
            }
        }
    }
    rc=0;
done:
    free(logits);
    lep_qwen_context_free(ctx[0]);lep_qwen_context_free(ctx[1]);lep_qwen_model_close(m);
    return rc;
}
