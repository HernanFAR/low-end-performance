#include "lep/matvec_avx2.h"
#include "lep/q8_avx2.h"
#include "lep/q8_quant.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
/* Independent from lep_matvec V0001: preserve all Q8 quantization and FP64 reduction semantics.
   SIMD is used for signed INT8 dot only, with a runtime CPUID+OSXSAVE guard. */
int lep_matvec_avx2(const lep_matrix *m,const float *x,float *y,void *scratch,size_t scratch_bytes){
    if(!m||!x||!y||!lep_matrix_valid(m))return 0;
    if(m->type!=LEP_GGUF_Q8_0)return lep_matvec(m,x,y,scratch,scratch_bytes);
    if(!lep_cpu_avx2())return 0;
    const size_t stride=(m->cols/32)*34;
    if(!scratch||scratch_bytes<stride)return 0;
    uint8_t *q=scratch;
    for(size_t b=0;b<m->cols/32;++b)
        if(!lep_q8_quantize_ref_block(x+b*32,q+b*34))return 0;
    for(size_t row=0;row<m->rows;++row){
        double sum=lep_q8_dot_avx2(m->data+row*stride,q,m->cols/32);
        if(!isfinite(sum)||fabs(sum)>FLT_MAX)return 0;
        y[row]=(float)sum;
    }
    return 1;
}
