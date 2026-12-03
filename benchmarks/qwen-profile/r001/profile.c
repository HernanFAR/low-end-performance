#define _POSIX_C_SOURCE 200809L
#include "lep/qwen_profile.h"
#include "../../qwen-forward/r001/tokens.h"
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
enum { PAIRS=5, MODES=2 };
typedef struct { uint64_t fingerprint; double checksum, seconds; } observation;
static double now(void) {
#ifdef _WIN32
    LARGE_INTEGER t,f;
    if(!QueryPerformanceCounter(&t)||!QueryPerformanceFrequency(&f)) abort();
    return (double)t.QuadPart/(double)f.QuadPart;
#else
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t)) abort();
    return (double)t.tv_sec+(double)t.tv_nsec*1e-9;
#endif
}
static uint64_t fingerprint(const float *x) {
    uint64_t s=UINT64_C(14695981039346656037);
    const unsigned char *b=(const unsigned char *)x;
    for(size_t i=0;i<LEP_QW_VOCAB*sizeof(float);++i) {s^=b[i];s*=UINT64_C(1099511628211);}
    return s;
}
static void stage_array(const double *x) {
    putchar('[');
    for(unsigned i=0;i<LEP_P_STAGES;++i) {
        if(i)putchar(',');
        printf("%.17g",x[i]);
    }
    putchar(']');
}
int main(int argc,char **argv) {
    if(argc!=2)return 2;
    if(!lep_qwen_backend_available(LEP_QWEN_AVX2))return 77;
    char error[256];
    lep_qwen_model *m=lep_qwen_model_open(argv[1],error,sizeof error);
    if(!m){fprintf(stderr,"%s\n",error);return 1;}
    lep_qwen_context *ctx[MODES]={0};
    float *logits=malloc(LEP_QW_VOCAB*sizeof(float));
    int rc=1;
    ctx[0]=lep_qwen_context_new_backend(m,LEP_FORWARD_CONTEXT,LEP_QWEN_AVX2);
    ctx[1]=lep_qwen_context_new_backend(m,LEP_FORWARD_CONTEXT,LEP_QWEN_AVX2);
    if(!ctx[0]||!ctx[1]||!logits)goto done;
    for(int pair=-1;pair<PAIRS;++pair) {
        observation values[MODES][LEP_FORWARD_TOKENS]={0};
        for(int step=0;step<MODES;++step) {
            int mode=(pair<0||pair%2==0)?step:1-step;
            lep_qwen_profile prof={0};
            lep_qwen_context_reset(ctx[mode]);
            for(unsigned p=0;p<LEP_FORWARD_TOKENS;++p) {
                double stage_before[LEP_P_STAGES]={0};
                double internal_before=prof.total_seconds;
                if(mode)memcpy(stage_before,prof.stage_seconds,sizeof stage_before);
                double begin=now();
                int ok=mode?
                    lep_qwen_step_profiled(ctx[mode],lep_forward_tokens[p],logits,LEP_QW_VOCAB,&prof):
                    lep_qwen_step(ctx[mode],lep_forward_tokens[p],logits,LEP_QW_VOCAB,NULL,NULL);
                double elapsed=now()-begin;
                if(!ok||elapsed<=0||!isfinite(elapsed)||lep_qwen_position(ctx[mode])!=p+1)goto done;
                double sum=0;
                for(size_t j=0;j<LEP_QW_VOCAB;++j) {
                    if(!isfinite(logits[j]))goto done;
                    sum+=(double)logits[j];
                }
                uint64_t digest=fingerprint(logits);
                if(pair>=0) {
                    values[mode][p]=(observation){digest,sum,elapsed};
                    printf("{\"kind\":\"sample\",\"pair\":%d,\"mode\":\"%s\",\"position\":%u,\"token\":%u,\"seconds\":%.17g,\"checksum\":%.17g,\"logits_fnv64\":\"%016llx\"",
                           pair,mode?"profiled":"plain",p,lep_forward_tokens[p],elapsed,sum,(unsigned long long)digest);
                    if(mode) {
                        double delta[LEP_P_STAGES];
                        for(unsigned j=0;j<LEP_P_STAGES;++j)delta[j]=prof.stage_seconds[j]-stage_before[j];
                        printf(",\"internal_seconds\":%.17g,\"stages\":",prof.total_seconds-internal_before);
                        stage_array(delta);
                    }
                    puts("}");fflush(stdout);
                }
            }
            if(mode) {
                if(prof.steps!=LEP_FORWARD_TOKENS)goto done;
                for(unsigned stage=0;stage<LEP_P_STAGES;++stage) {
                    unsigned expected=(stage==LEP_P_EMBED||stage==LEP_P_FINAL_NORM||stage==LEP_P_HEAD)?
                        LEP_FORWARD_TOKENS:LEP_QW_LAYERS*LEP_FORWARD_TOKENS;
                    if(prof.stage_events[stage]!=expected) {
                        fprintf(stderr,"wrong event count stage=%u got=%u expected=%u\n",stage,prof.stage_events[stage],expected);
                        goto done;
                    }
                }
                if(pair>=0)for(unsigned layer=0;layer<LEP_QW_LAYERS;++layer) {
                    printf("{\"kind\":\"layer\",\"pair\":%d,\"layer\":%u,\"stages\":",pair,layer);
                    stage_array(prof.layer_seconds[layer]);
                    puts("}");fflush(stdout);
                }
            }
        }
        if(pair>=0)for(unsigned p=0;p<LEP_FORWARD_TOKENS;++p) {
            if(values[0][p].fingerprint!=values[1][p].fingerprint||
               values[0][p].checksum!=values[1][p].checksum) {
                fprintf(stderr,"profiling modified logits pair=%d pos=%u\n",pair,p);
                rc=4;goto done;
            }
        }
    }
    rc=0;
done:
    free(logits);
    lep_qwen_context_free(ctx[0]);lep_qwen_context_free(ctx[1]);
    lep_qwen_model_close(m);return rc;
}
