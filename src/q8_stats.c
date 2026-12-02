#include "lep/q8_stats.h"
#include "lep/q8.h"
#include <math.h>

unsigned lep_q8_signed_width(uint8_t code) {
    const int x=lep_i8(code);
    if(x==0)return 0;
    for(unsigned w=1;w<8;++w){
        const int m=1<<(w-1);
        if(x>=-m&&x<m)return w;
    }
    return 8;
}
static unsigned maxu(unsigned a,unsigned b){return a>b?a:b;}
int lep_q8_stats_add(lep_q8_stats *s,const uint8_t *blocks,size_t count) {
    if(!s||(!blocks&&count)||count>SIZE_MAX/34u||
       (uint64_t)count>UINT64_MAX/272u-s->blocks)return 0;
    unsigned widths[256];
    for(unsigned i=0;i<256;++i)widths[i]=lep_q8_signed_width((uint8_t)i);
    for(size_t b=0;b<count;++b){
        const uint8_t *p=blocks+b*34;
        const unsigned scale=lep_q8_scale(p);
        ++s->scale_bits[scale];
        ++s->scale_exponents[(scale>>10)&31u];
        if((scale&32767u)==0)++s->zero_scales;
        if((scale&31744u)==31744u)++s->nonfinite_scales;
        unsigned w4[8];
        for(unsigned g=0;g<8;++g){
            unsigned m=0;
            for(unsigned j=0;j<4;++j){
                const unsigned q=p[2+g*4+j];
                ++s->codes[q];m=maxu(m,widths[q]);
            }
            w4[g]=m;++s->widths[0][m];
        }
        unsigned w8[4],w16[2];
        for(unsigned g=0;g<4;++g){
            w8[g]=maxu(w4[g*2],w4[g*2+1]);++s->widths[1][w8[g]];
        }
        for(unsigned g=0;g<2;++g){
            w16[g]=maxu(w8[g*2],w8[g*2+1]);++s->widths[2][w16[g]];
        }
        unsigned m=maxu(w16[0],w16[1]);++s->widths[3][m];
        if(m==0)++s->zero_blocks;
    }
    s->blocks+=(uint64_t)count;return 1;
}
static uint64_t sum(const uint64_t *a,size_t n){
    uint64_t v=0;for(size_t i=0;i<n;++i)v+=a[i];return v;
}
int lep_q8_stats_valid(const lep_q8_stats *s){
    if(!s||s->blocks>UINT64_MAX/272u||
       sum(s->codes,256)!=s->blocks*32||
       sum(s->scale_exponents,32)!=s->blocks||
       sum(s->scale_bits,65536)!=s->blocks||
       s->zero_scales>s->blocks||s->nonfinite_scales>s->blocks||
       s->zero_blocks!=s->widths[3][0])return 0;
    for(unsigned i=0;i<4;++i)
        if(sum(s->widths[i],9)!=s->blocks*(8u>>i))return 0;
    return 1;
}
double lep_hist_entropy(const uint64_t *hist,size_t n,uint64_t count){
    if(!count)return 0.0;
    double h=0.0;
    for(size_t i=0;i<n;++i)if(hist[i]){
        double p=(double)hist[i]/(double)count;
        h-=p*log2(p);
    }
    return h;
}
uint64_t lep_q8_packed_bits(const lep_q8_stats *s,unsigned k){
    if(!s||k>=4)return 0;
    uint64_t n=0;
    for(unsigned w=0;w<=8;++w)n+=s->widths[k][w]*w*(4u<<k);
    return n+s->blocks*(16u+4u*(8u>>k));
}
