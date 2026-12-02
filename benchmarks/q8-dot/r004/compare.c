#define _POSIX_C_SOURCE 200809L
#include "lep/q8_avx2.h"
#include "lep/q8_quant.h"
#include "lep/fixture.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
enum {ROWS=512,PASSES=8,WARMUP=2,PAIRS=9};
static ggml_vec_dot_t upstream_dot;
static double dot_ggml(const uint8_t *x,const uint8_t *y,size_t b){
    float s=0;upstream_dot((int)(b*32),&s,0,x,0,y,0,1);return s;
}
typedef double (*dot_fn)(const uint8_t*,const uint8_t*,size_t);
static double now(void){
    struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))abort();
    return (double)t.tv_sec+(double)t.tv_nsec*1e-9;
}
static double scan(dot_fn dot,const uint8_t *w,const uint8_t *x,size_t b){
    double s=0;for(int p=0;p<PASSES;++p)for(int r=0;r<ROWS;++r)s+=dot(w+(size_t)r*b*34,x,b);
    return s;
}
static void normal_domain(uint8_t *p,size_t blocks){
    for(size_t b=0;b<blocks;++b)for(unsigned j=2;j<34;++j)if(p[b*34+j]==128)p[b*34+j]=129;
}
static double abs_sum(const uint8_t *x,const uint8_t *y,size_t b){
    double s=0;
    for(size_t i=0;i<b;++i){
        const uint8_t *a=x+i*34,*c=y+i*34;
        double d=fabs((double)lep_half_to_f32(lep_q8_scale(a))*lep_half_to_f32(lep_q8_scale(c)));
        for(unsigned j=2;j<34;++j)s+=d*abs(lep_i8(a[j])*lep_i8(c[j]));
    }return s;
}
static int quantizer_test(void){
    const struct ggml_type_traits *t=ggml_get_type_traits(GGML_TYPE_Q8_0);
    const struct ggml_type_traits_cpu *c=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    if(!t->from_float_ref||!c->from_float||t->type_size!=34||t->blck_size!=32)return 0;
    uint32_t state=0x943a8f01u;unsigned mismatches=0,cpu_code_diff=0,cpu_scale_diff=0;
    for(unsigned k=0;k<1024;++k){
        float x[32]={0};_Alignas(32) uint8_t a[34],b[34],d[34];
        if(k==1){x[0]=127;x[1]=-127;x[2]=0.5f;x[3]=-0.5f;}
        if(k>=2)for(unsigned j=0;j<32;++j){
            int v=(int)(lep_random(&state)%65536u)-32768;
            x[j]=ldexpf((float)v,(int)(k%31)-23);
        }
        if(!lep_q8_quantize_ref_block(x,a))return 0;
        t->from_float_ref(x,b,32);c->from_float(x,d,32);
        if(memcmp(a,b,34))++mismatches;
        if(memcmp(b,d,2))++cpu_scale_diff;
        for(unsigned j=2;j<34;++j)if(b[j]!=d[j])++cpu_code_diff;
    }
    printf("{\"kind\":\"quantization\",\"blocks\":1024,\"scalar_ref_block_mismatches\":%u,\"cpu_vs_ref_code_differences\":%u,\"cpu_vs_ref_scale_differences\":%u}\n",mismatches,cpu_code_diff,cpu_scale_diff);
    return mismatches==0;
}
static void edge_test(void){
    const uint8_t vals[]={128,129,255,0,1,127};
    unsigned mismatches=0,cases=0;
    for(unsigned i=0;i<6;++i)for(unsigned j=0;j<6;++j){
        if(vals[i]!=128&&vals[j]!=128)continue;
        _Alignas(32) uint8_t a[34]={0,0x3c},b[34]={0,0x3c};
        memset(a+2,vals[i],32);memset(b+2,vals[j],32);
        double ref=lep_q8_dot_scalar(a,b,1),got=dot_ggml(a,b,1);
        if(ref!=got)++mismatches;
        ++cases;
        printf("{\"kind\":\"edge\",\"x\":%d,\"y\":%d,\"reference\":%.17g,\"ggml\":%.17g}\n",lep_i8(vals[i]),lep_i8(vals[j]),ref,got);
    }
    printf("{\"kind\":\"edge_summary\",\"cases\":%u,\"upstream_mismatches\":%u}\n",cases,mismatches);
}
int main(void){
    if(!lep_cpu_avx2()||!__builtin_cpu_supports("fma")||!__builtin_cpu_supports("f16c")){
        fputs("SKIP: required ISA unavailable\n",stderr);return 77;
    }
    ggml_cpu_init();
    const struct ggml_type_traits_cpu *t=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    if(!t||!t->vec_dot||t->vec_dot_type!=GGML_TYPE_Q8_0)return 2;
    upstream_dot=t->vec_dot;
    if(!quantizer_test())return 3;
    edge_test();
    static const size_t dims[]={1024,2048,3072};
    dot_fn fs[]={lep_q8_dot_scalar,lep_q8_dot_avx2,dot_ggml};
    const char *names[]={"v0001","v0002","ggml-b12734"};
    volatile double sink=0;
    for(unsigned j=0;j<3;++j){
        size_t n=dims[j],b=n/32,stride=b*34,bytes=stride*ROWS;
        uint8_t *w=malloc(bytes),*x=malloc(stride);
        if(!w||!x){free(w);free(x);return 2;}
        uint32_t state=UINT32_C(0x8159a4d3)^(uint32_t)n;
        lep_fixture(w,b*ROWS,&state);lep_fixture(x,b,&state);
        normal_domain(w,b*ROWS);normal_domain(x,b);
        uint64_t hash=lep_fixture_hash(x,stride,lep_fixture_hash(w,bytes,LEP_FNV_OFFSET));
        double max_abs=0,max_ratio=0;
        for(unsigned r=0;r<ROWS;++r){
            const uint8_t *row=w+r*stride;
            double a=fs[0](row,x,b),c=fs[1](row,x,b),g=fs[2](row,x,b),err=fabs(g-a);
            double tol=2e-5*abs_sum(row,x,b)+1e-6;
            if(a!=c||!isfinite(g)||err>tol){fprintf(stderr,"differential failure at %zu/%u\n",n,r);free(w);free(x);return 4;}
            if(err>max_abs)max_abs=err;
            if(err/tol>max_ratio)max_ratio=err/tol;
        }
        printf("{\"kind\":\"differential\",\"dimension\":%zu,\"dots\":%d,\"max_abs_error\":%.17g,\"max_tolerance_fraction\":%.17g}\n",n,ROWS,max_abs,max_ratio);
        for(int k=0;k<WARMUP;++k)for(unsigned v=0;v<3;++v)sink=scan(fs[v],w,x,b);
        for(unsigned k=0;k<PAIRS;++k)for(unsigned order=0;order<3;++order){
            unsigned v=(k+order)%3;
            double start=now(),value=scan(fs[v],w,x,b),duration=now()-start;sink=value;
            if(!isfinite(value)||duration<=0){free(w);free(x);return 5;}
            printf("{\"kind\":\"timing\",\"dimension\":%zu,\"triplet\":%u,\"order\":%u,\"variant\":\"%s\",\"seconds\":%.17g,\"dots\":%d,\"weight_bytes\":%zu,\"fixture_fnv64\":\"%016" PRIx64 "\",\"checksum\":%.17g}\n",n,k,order,names[v],duration,ROWS*PASSES,bytes*PASSES,hash,value);
            fflush(stdout);
        }
        free(w);free(x);
    }
    (void)sink;return 0;
}
