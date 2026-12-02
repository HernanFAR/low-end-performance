#include "lep/transformer.h"
#include "lep/q8_quant.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"line %d: %s\n",__LINE__,#x);return 1;}}while(0)
static int closef(float a,double b){return fabs((double)a-b)<=2e-6*fmax(1.0,fabs(b));}
static void putf(uint8_t *p,float f){
    uint32_t v;memcpy(&v,&f,4);for(unsigned i=0;i<4;++i)p[i]=(uint8_t)(v>>(8*i));
}
int main(void){
    uint8_t f[16];putf(f,1);putf(f+4,2);putf(f+8,-3);putf(f+12,4);
    lep_matrix m={f,16,2,2,LEP_GGUF_F32};
    float x[4]={2,3,1,-1},y[4];
    CHECK(lep_matrix_valid(&m)&&lep_matrix_scratch(&m)==0);
    CHECK(lep_matmul(&m,x,2,y,NULL,0)&&y[0]==8&&y[1]==6&&y[2]==-1&&y[3]==-7);
    CHECK(lep_matrix_row(&m,1,y)&&y[0]==-3&&y[1]==4);
    m.bytes=15;CHECK(!lep_matvec(&m,x,y,NULL,0));m.bytes=16;
    CHECK(!lep_matrix_row(&m,2,y));
    uint8_t half[]={0,0x3c,0,0x40,0,0xc2,0,0x44};
    uint8_t scratch[34];
    m=(lep_matrix){half,8,2,2,LEP_GGUF_F16};
    CHECK(lep_matvec(&m,x,y,scratch,sizeof scratch)&&y[0]==8&&y[1]==6);
    CHECK(!lep_matvec(&m,x,y,scratch,3));
    uint8_t q[68]={0,0x3c};q[34]=0;q[35]=0x38;
    q[2]=2;q[3]=255;q[36]=4;q[37]=2;
    float in[32]={127,2};
    m=(lep_matrix){q,68,2,32,LEP_GGUF_Q8_0};
    CHECK(lep_matvec(&m,in,y,scratch,sizeof scratch)&&y[0]==252&&y[1]==256);
    float row[32];CHECK(lep_matrix_row(&m,1,row)&&row[0]==2&&row[1]==1);
    m.cols=31;CHECK(!lep_matrix_valid(&m));
    m.cols=32;m.rows=SIZE_MAX;CHECK(!lep_matrix_valid(&m));
    float z[]={3,4},g[]={1,2};
    CHECK(lep_rmsnorm(z,g,2,1e-6f,y));
    CHECK(closef(y[0],3/sqrt(12.5+1e-6))&&closef(y[1],8/sqrt(12.5+1e-6)));
    CHECK(lep_rmsnorm(z,g,2,1e-6f,z)&&z[0]==y[0]&&z[1]==y[1]);
    CHECK(!lep_rmsnorm(z,g,2,0,y));
    float logits[]={1000,1001,-INFINITY},shift[]={0,1,-INFINITY};
    CHECK(lep_softmax(logits,3,y)&&lep_softmax(shift,3,shift));
    CHECK(closef(y[0],1/(1+exp(1)))&&y[2]==0&&memcmp(y,shift,3*sizeof(float))==0);
    float bad[]={-INFINITY,-INFINITY};CHECK(!lep_softmax(bad,2,bad));
    bad[0]=NAN;CHECK(!lep_softmax(bad,2,bad));
    float gate[]={-2,0,2},up[]={3,4,-1};
    CHECK(lep_swiglu(gate,up,3,y)&&closef(y[0],-6/(1+exp(2)))&&y[1]==0&&closef(y[2],-2/(1+exp(-2))));
    float rot[]={1,2,3,4,5,6,7,8},copy[8];memcpy(copy,rot,sizeof rot);
    CHECK(lep_rope_neox(rot,2,4,0,10000)&&memcmp(copy,rot,sizeof rot)==0);
    CHECK(lep_rope_neox(rot,2,4,1,10000));
    CHECK(closef(rot[0],cos(1)-3*sin(1))&&closef(rot[2],sin(1)+3*cos(1)));
    CHECK(closef(rot[1],2*cos(.01)-4*sin(.01)));
    CHECK(!lep_rope_neox(rot,2,3,1,10000));
    /* Four query heads, two KV heads, two dims, two positions. */
    float query[]={1,0,0,1,2,0,0,2};
    uint16_t k[8],v[8];
    float keys[]={1,0,0,1,0,1,1,0},vals[]={2,4,6,8,10,12,14,16};
    for(unsigned i=0;i<8;++i){k[i]=lep_f32_to_half(keys[i]);v[i]=lep_f32_to_half(vals[i]);}
    float att[8],scores[2];
    CHECK(lep_gqa(query,k,v,1,4,2,2,0,att,scores,2));
    CHECK(att[0]==2&&att[2]==2&&att[4]==6&&att[6]==6);
    CHECK(lep_gqa(query,k,v,2,4,2,2,0,att,scores,2));
    double p=1/(1+exp(-1/sqrt(2.0))),r=1/(1+exp(-2/sqrt(2.0)));
    CHECK(closef(att[0],p*2+(1-p)*10)&&closef(att[2],(1-p)*2+p*10));
    CHECK(closef(att[4],(1-r)*6+r*14)&&closef(att[6],r*6+(1-r)*14));
    CHECK(lep_gqa(query,k,v,2,4,2,2,1,att,scores,2));
    CHECK(!lep_gqa(query,k,v,2,4,3,2,0,att,scores,2));
    CHECK(!lep_gqa(query,k,v,2,4,2,2,0,att,scores,1));
    return 0;
}
