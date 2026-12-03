#include "lep/qwen06.h"
#include "lep/matvec_avx2.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"line %d: %s\n",__LINE__,#x);return 1;}}while(0)
static int matrix_case(size_t rows,size_t cols){
    const size_t stride=cols/32*34;
    uint8_t *weights=malloc(rows*stride),*scratch=malloc(stride);
    float *x=malloc(cols*sizeof(float)),*a=malloc(rows*sizeof(float)),*b=malloc(rows*sizeof(float));
    if(!weights||!scratch||!x||!a||!b){free(weights);free(scratch);free(x);free(a);free(b);return 0;}
    for(size_t r=0;r<rows;++r)for(size_t i=0;i<cols/32;++i){
        uint8_t *p=weights+r*stride+i*34;
        p[0]=0; p[1]=0x38; /* 0.5 exact binary16 */
        for(size_t j=0;j<32;++j)p[2+j]=(uint8_t)(int)((int)((r*17+i*31+j*13)%255)-127);
    }
    for(size_t i=0;i<cols;++i)x[i]=((int)(i%71)-35)*0.0125f;
    lep_matrix m={weights,rows*stride,rows,cols,LEP_GGUF_Q8_0};
    int ok=lep_matvec(&m,x,a,scratch,stride)&&lep_matvec_avx2(&m,x,b,scratch,stride)
         &&memcmp(a,b,rows*sizeof(float))==0;
    if(stride>1&&lep_matvec_avx2(&m,x,b,scratch,stride-1))ok=0;
    m.cols=cols-1;if(lep_matvec_avx2(&m,x,b,scratch,stride))ok=0;
    free(weights);free(scratch);free(x);free(a);free(b);return ok;
}
int main(void){
    CHECK(lep_qwen_backend_available(LEP_QWEN_SCALAR));
    CHECK(!lep_qwen_backend_available((lep_qwen_backend)255));
    if(!lep_qwen_backend_available(LEP_QWEN_AVX2))return 77;
    CHECK(matrix_case(16,1024));
    CHECK(matrix_case(33,2048));
    CHECK(matrix_case(64,3072));
    CHECK(!lep_qwen_context_new_backend(NULL,128,LEP_QWEN_AVX2));
    return 0;
}
