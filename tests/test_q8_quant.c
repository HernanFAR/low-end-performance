#include "lep/q8_quant.h"
#include "lep/q8.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"line %d: %s\n",__LINE__,#x);return 1;}}while(0)
int main(void){
    for(unsigned h=0;h<65536;++h){
        if((h&0x7c00u)==0x7c00u)continue;
        CHECK(lep_f32_to_half(lep_half_to_f32((uint16_t)h))==h);
    }
    for(unsigned h=0;h<0x7bff;++h){
        float a=lep_half_to_f32((uint16_t)h),b=lep_half_to_f32((uint16_t)(h+1));
        float mid=(a+b)*0.5f;
        CHECK(lep_f32_to_half(mid)==(uint16_t)((h&1u)?h+1:h));
        CHECK(lep_f32_to_half(-mid)==(uint16_t)(0x8000u|((h&1u)?h+1:h)));
    }
    CHECK(lep_f32_to_half(65504.0f)==0x7bffu);
    CHECK(lep_f32_to_half(65520.0f)==0x7c00u);
    float x[32]={0};uint8_t b[34],old[34];
    CHECK(lep_q8_quantize_ref_block(x,b));
    for(unsigned i=0;i<34;++i)CHECK(b[i]==0);
    x[0]=127;x[1]=-127;x[2]=0.5f;x[3]=-0.5f;
    CHECK(lep_q8_quantize_ref_block(x,b));
    CHECK(lep_q8_scale(b)==0x3c00&&lep_i8(b[2])==127&&lep_i8(b[3])==-127&&
          lep_i8(b[4])==1&&lep_i8(b[5])==-1);
    for(unsigned i=6;i<34;++i)CHECK(b[i]==0);
    memcpy(old,b,34);x[4]=INFINITY;
    CHECK(!lep_q8_quantize_ref_block(x,b)&&memcmp(old,b,34)==0);
    x[4]=NAN;CHECK(!lep_q8_quantize_ref_block(x,b)&&memcmp(old,b,34)==0);
    return 0;
}
