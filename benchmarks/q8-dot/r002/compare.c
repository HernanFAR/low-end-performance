#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif
#include "lep/q8_avx2.h"
#include "lep/fixture.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_seconds(void) {
    LARGE_INTEGER c,f;
    if (!QueryPerformanceFrequency(&f)||!QueryPerformanceCounter(&c)) abort();
    return (double)c.QuadPart/(double)f.QuadPart;
}
#else
#include <time.h>
static double now_seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t)!=0) abort();
    return (double)t.tv_sec+(double)t.tv_nsec*1e-9;
}
#endif
enum { ROWS=512, PASSES=8, WARMUP=2, PAIRS=9 };
typedef double (*dot_fn)(const uint8_t*,const uint8_t*,size_t);
static double scan(dot_fn dot,const uint8_t *w,const uint8_t *x,size_t blocks) {
    double sum=0;
    const size_t stride=blocks*LEP_Q8_BYTES;
    for (size_t p=0;p<PASSES;++p)
        for (size_t r=0;r<ROWS;++r)
            sum+=dot(w+r*stride,x,blocks);
    return sum;
}
int main(void) {
    if (!lep_cpu_avx2()) { fputs("SKIP: AVX2 unavailable\n",stderr); return 77; }
    static const size_t dims[]={1024,2048,3072};
    dot_fn funcs[]={lep_q8_dot_scalar,lep_q8_dot_avx2};
    const char *names[]={"v0001","v0002"};
    volatile double sink=0;
    for(size_t j=0;j<sizeof dims/sizeof dims[0];++j) {
        size_t n=dims[j],blocks=n/32,stride=blocks*34,bytes=stride*ROWS;
        uint8_t *w=malloc(bytes),*x=malloc(stride);
        if(!w||!x){free(w);free(x);return 2;}
        uint32_t state=UINT32_C(0x8159a4d3)^(uint32_t)n;
        lep_fixture(w,blocks*ROWS,&state);lep_fixture(x,blocks,&state);
        uint64_t hash=lep_fixture_hash(x,stride,lep_fixture_hash(w,bytes,LEP_FNV_OFFSET));
        for(int warm=0;warm<WARMUP;++warm)
            for(int v=0;v<2;++v) sink=scan(funcs[v],w,x,blocks);
        for(int pair=0;pair<PAIRS;++pair){
            double value[2],duration[2];
            for(int order=0;order<2;++order){
                int v=(pair+order)%2;
                double t=now_seconds();
                value[v]=scan(funcs[v],w,x,blocks);
                duration[v]=now_seconds()-t;
                sink=value[v];
            }
            if(value[0]!=value[1]||!isfinite(value[0])||!(duration[0]>0)||!(duration[1]>0)){
                free(w);free(x);return 3;
            }
            for(int order=0;order<2;++order){
                int v=(pair+order)%2;
                printf("{\"dimension\":%zu,\"pair\":%d,\"order\":%d,\"variant\":\"%s\","
                       "\"seconds\":%.17g,\"dots\":%d,\"weight_bytes\":%zu,"
                       "\"fixture_fnv64\":\"%016" PRIx64 "\",\"checksum\":%.17g}\n",
                       n,pair,order,names[v],duration[v],ROWS*PASSES,bytes*PASSES,hash,value[v]);
            }
            fflush(stdout);
        }
        free(w);free(x);
    }
    (void)sink;
    return 0;
}
