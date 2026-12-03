#include "lep/matvec_f16c.h"
#include "lep/q8_avx2.h"
#include "lep/q8_quant.h"
#include <float.h>
#include <math.h>
#include <immintrin.h>
/* V0003: convert eight IEEE binary16 operands via F16C, preserving V0002
   per-element sequential FP64 accumulation. FP16*FP16 is exactly representable
   in FP32; the product has at most 22 significant bits and exponent >= -48. */
int lep_matvec_f16c(const lep_matrix *m,const float *x,float *y,void *scratch,size_t scratch_bytes){
    if(!m||!x||!y||!lep_matrix_valid(m))return 0;
    if(m->type!=LEP_GGUF_F16)return lep_matvec(m,x,y,scratch,scratch_bytes);
    if(!lep_cpu_f16c())return 0;
    const size_t stride=m->cols*2;
    if(!scratch||scratch_bytes<stride)return 0;
    unsigned char *q=(unsigned char *)scratch;
    for(size_t i=0;i<m->cols;++i){
        uint16_t half=lep_f32_to_half(x[i]);
        if((half&0x7c00u)==0x7c00u)return 0;
        q[2*i]=(unsigned char)half;
        q[2*i+1]=(unsigned char)(half>>8);
    }
    for(size_t row=0;row<m->rows;++row){
        const unsigned char *p=m->data+row*stride;
        double sum=0.0;
        size_t i=0;
        for(;i+8<=m->cols;i+=8){
            __m128i a=_mm_loadu_si128((const __m128i *)(const void *)(p+i*2));
            __m128i b=_mm_loadu_si128((const __m128i *)(const void *)(q+i*2));
            __m256 v=_mm256_mul_ps(_mm256_cvtph_ps(a),_mm256_cvtph_ps(b));
            float products[8];
            _mm256_storeu_ps(products,v);
            for(unsigned j=0;j<8;++j)sum+=(double)products[j];
        }
        for(;i<m->cols;++i){
            uint16_t a=(uint16_t)((unsigned)p[i*2]|((unsigned)p[i*2+1]<<8));
            uint16_t b=(uint16_t)((unsigned)q[i*2]|((unsigned)q[i*2+1]<<8));
            sum+=(double)lep_half_to_f32(a)*lep_half_to_f32(b);
        }
        if(!isfinite(sum)||fabs(sum)>FLT_MAX)return 0;
        y[row]=(float)sum;
    }
    return 1;
}
