#define _POSIX_C_SOURCE 200809L
#include "lep/qwen06.h"
#include "tokens.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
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
int main(int argc,char **argv){
    if(argc!=2)return 2;
    char error[256];lep_qwen_model *m=lep_qwen_model_open(argv[1],error,sizeof error);
    if(!m){fprintf(stderr,"%s\n",error);return 1;}
    lep_qwen_context *c=lep_qwen_context_new(m,LEP_FORWARD_CONTEXT);
    float *logits=malloc(LEP_QW_VOCAB*sizeof(float));int rc=1;
    if(!c||!logits)goto done;
    if(lep_qwen_step(c,LEP_QW_VOCAB,logits,LEP_QW_VOCAB,NULL,NULL)||
       lep_qwen_step(c,0,logits,1,NULL,NULL)||lep_qwen_position(c)!=0)goto done;
    for(int rep=-1;rep<3;++rep){
        lep_qwen_context_reset(c);
        for(unsigned i=0;i<LEP_FORWARD_TOKENS;++i){
            double start=now();
            if(!lep_qwen_step(c,lep_forward_tokens[i],logits,LEP_QW_VOCAB,NULL,NULL))goto done;
            double elapsed=now()-start,sum=0;
            for(unsigned j=0;j<LEP_QW_VOCAB;++j){if(!isfinite(logits[j]))goto done;sum+=logits[j];}
            if(elapsed<=0||!isfinite(sum)||lep_qwen_position(c)!=i+1)goto done;
            if(rep>=0)printf("{\"sample\":%d,\"position\":%u,\"token\":%u,\"seconds\":%.17g,\"checksum\":%.17g}\n",
                rep,i,lep_forward_tokens[i],elapsed,sum);
            fflush(stdout);
        }
    }
    rc=0;
done:
    free(logits);lep_qwen_context_free(c);lep_qwen_model_close(m);return rc;
}
