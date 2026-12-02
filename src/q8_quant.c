#include "lep/q8_quant.h"
#include <math.h>
#include <string.h>
uint16_t lep_f32_to_half(float x){
    uint32_t bits;memcpy(&bits,&x,sizeof bits);
    unsigned sign=(bits>>16)&0x8000u,exp=(bits>>23)&255u;
    uint32_t mant=bits&0x7fffffu;
    if(exp==255u)return (uint16_t)(sign|0x7c00u|(mant?0x200u:0));
    if(exp==0u)return (uint16_t)sign;
    int e=(int)exp-112;
    if(e>=31)return (uint16_t)(sign|0x7c00u);
    unsigned shift=13;
    uint32_t prefix=0;
    if(e<=0){
        if(e < -10)return (uint16_t)sign;
        mant|=0x800000u;shift=(unsigned)(14-e);
    }else prefix=(uint32_t)e<<10;
    uint32_t q=mant>>shift,rem=mant&((UINT32_C(1)<<shift)-1),mid=UINT32_C(1)<<(shift-1);
    if(rem>mid||(rem==mid&&(q&1u)))++q;
    return (uint16_t)(sign|(prefix+q));
}
int lep_q8_quantize_ref_block(const float x[32],uint8_t out[34]){
    if(!x||!out)return 0;
    float a=0;
    for(unsigned i=0;i<32;++i){
        if(!isfinite(x[i]))return 0;
        float v=fabsf(x[i]);if(v>a)a=v;
    }
    float d=a/127.0f;
    if(a!=0.0f&&d==0.0f)return 0;
    float id=d?1.0f/d:0.0f;
    uint16_t h=lep_f32_to_half(d);
    if(!isfinite(id)||(h&0x7c00u)==0x7c00u)return 0;
    uint8_t b[34];b[0]=(uint8_t)h;b[1]=(uint8_t)(h>>8);
    for(unsigned i=0;i<32;++i){
        float q=roundf(x[i]*id);
        if(!isfinite(q)||q< -127.0f||q>127.0f)return 0;
        b[i+2]=(uint8_t)(int)q;
    }
    memcpy(out,b,sizeof b);return 1;
}
