#include "lep/qwen06.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"line %d: %s\n",__LINE__,#x);return 1;}}while(0)
static lep_matrix zero_matrix(const uint8_t *zero,size_t rows,size_t cols){
    return (lep_matrix){zero,rows*(cols/32)*34,rows,cols,LEP_GGUF_Q8_0};
}
int main(void){
    size_t max_bytes=LEP_QW_H*(LEP_QW_FF/32)*34;
    uint8_t *zero=calloc(1,max_bytes);lep_qwen_layer *l=calloc(1,sizeof *l);lep_qwen_workspace *w=calloc(1,sizeof *w);
    CHECK(zero&&l&&w);
    l->q=zero_matrix(zero,LEP_QW_Q,LEP_QW_H);
    l->k=l->v=zero_matrix(zero,LEP_QW_H,LEP_QW_H);
    l->o=zero_matrix(zero,LEP_QW_H,LEP_QW_Q);
    l->gate=l->up=zero_matrix(zero,LEP_QW_FF,LEP_QW_H);
    l->down=zero_matrix(zero,LEP_QW_H,LEP_QW_FF);
    float h[LEP_QW_H],old[LEP_QW_H],scores[2];
    uint16_t k[2*LEP_QW_H],v[2*LEP_QW_H];
    for(unsigned i=0;i<LEP_QW_H;++i){h[i]=(float)((int)(i%23)-11)/7.0f;l->attn_norm[i]=l->ffn_norm[i]=1;}
    for(unsigned i=0;i<LEP_QW_D;++i)l->q_norm[i]=l->k_norm[i]=1;
    memcpy(old,h,sizeof h);memset(k,0xff,sizeof k);memset(v,0xff,sizeof v);
    w->scores=scores;w->scores_count=2;
    CHECK(lep_qwen_layer_step(l,h,k,v,2,0,w)&&memcmp(h,old,sizeof h)==0);
    for(unsigned i=0;i<LEP_QW_H;++i)CHECK((k[i]&0x7fffu)==0&&(v[i]&0x7fffu)==0&&k[i+LEP_QW_H]==0xffffu);
    CHECK(lep_qwen_layer_step(l,h,k,v,2,1,w)&&memcmp(h,old,sizeof h)==0);
    CHECK(!lep_qwen_layer_step(l,h,k,v,2,2,w));
    l->q.rows=1;CHECK(!lep_qwen_layer_step(l,h,k,v,2,0,w));
    CHECK(!lep_qwen_context_new(NULL,128)&&!lep_qwen_model_open(NULL,NULL,0));
    free(zero);free(l);free(w);return 0;
}
