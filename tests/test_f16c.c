#include "lep/matvec_f16c.h"
#include "lep/q8_avx2.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"line %d: %s\n",__LINE__,#x);return 1;}}while(0)
static uint32_t rng=UINT32_C(0x5b973e8f);
static uint32_t next(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static int test_case(size_t rows,size_t cols){
    uint8_t *weight=malloc(rows*cols*2),*scratch=malloc(cols*2);
    float *x=malloc(cols*sizeof(float)),*a=malloc(rows*sizeof(float)),*b=malloc(rows*sizeof(float));
    if(!weight||!scratch||!x||!a||!b){free(weight);free(scratch);free(x);free(a);free(b);return 0;}
    for(size_t i=0;i<rows*cols;++i){
        uint16_t h=(uint16_t)(next()&0x7bffu);
        if(i%127==0)h=(uint16_t)(i%2?0x8001u:1u); /* signed subnormals */
        if(i%113==0)h=0; /* positive zero */
        if(i%173==0)h=0x8000u; /* negative zero */
        weight[i*2]=(uint8_t)h;weight[i*2+1]=(uint8_t)(h>>8);
    }
    for(size_t i=0;i<cols;++i){
        x[i]=(float)((int)(next()%1001)-500)*0.000125f;
        if(i%41==0)x[i]=-0.0f;
    }
    lep_matrix m={weight,rows*cols*2,rows,cols,LEP_GGUF_F16};
    int ok=lep_matvec(&m,x,a,scratch,cols*2)&&
        lep_matvec_f16c(&m,x,b,scratch,cols*2)&&memcmp(a,b,rows*sizeof(float))==0;
    if(lep_matvec_f16c(&m,x,b,scratch,cols*2-1))ok=0;
    x[0]=NAN;if(lep_matvec_f16c(&m,x,b,scratch,cols*2))ok=0;x[0]=0;
    weight[0]=0;weight[1]=0x7c;
    if(lep_matvec_f16c(&m,x,b,scratch,cols*2))ok=0;
    free(weight);free(scratch);free(x);free(a);free(b);return ok;
}
int main(void){
    if(!lep_cpu_f16c())return 77;
    CHECK(test_case(13,103));
    CHECK(test_case(64,1024));
    CHECK(test_case(33,2048));
    CHECK(test_case(8,3072));
    return 0;
}
