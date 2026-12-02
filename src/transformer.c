#include "lep/transformer.h"
#include "lep/q8.h"
#include "lep/q8_quant.h"
#include <float.h>
#include <math.h>
#include <string.h>

static int mul(size_t a,size_t b,size_t *out){
    if(a&&b>SIZE_MAX/a)return 0;
    *out=a*b;return 1;
}
static uint16_t u16(const uint8_t *p){return (uint16_t)((uint16_t)p[0]|(uint16_t)((uint16_t)p[1]<<8));}
static void put16(uint8_t *p,uint16_t h){p[0]=(uint8_t)h;p[1]=(uint8_t)(h>>8);}
static float f32(const uint8_t *p){
    uint32_t u=(uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);
    float x;memcpy(&x,&u,sizeof x);return x;
}
static int row_bytes(const lep_matrix *m,size_t *n){
    if(!m||!m->data||!m->rows||!m->cols)return 0;
    if(m->type==LEP_GGUF_F32)return mul(m->cols,4,n);
    if(m->type==LEP_GGUF_F16)return mul(m->cols,2,n);
    if(m->type==LEP_GGUF_Q8_0&&m->cols%32==0)return mul(m->cols/32,34,n);
    return 0;
}
int lep_matrix_valid(const lep_matrix *m){
    size_t stride,bytes;
    return row_bytes(m,&stride)&&mul(m->rows,stride,&bytes)&&bytes==m->bytes;
}
size_t lep_matrix_scratch(const lep_matrix *m){
    size_t stride;
    if(!lep_matrix_valid(m)||!row_bytes(m,&stride))return 0;
    return m->type==LEP_GGUF_F32?0:stride;
}
int lep_matrix_row(const lep_matrix *m,size_t row,float *out){
    size_t stride;
    if(!out||!lep_matrix_valid(m)||row>=m->rows||!row_bytes(m,&stride))return 0;
    const uint8_t *p=m->data+row*stride;
    if(m->type==LEP_GGUF_Q8_0){
        for(size_t b=0;b<m->cols/32;++b){
            float d=lep_half_to_f32(u16(p+b*34));if(!isfinite(d))return 0;
            for(unsigned i=0;i<32;++i)out[b*32+i]=d*(float)lep_i8(p[b*34+2+i]);
        }
    }else for(size_t i=0;i<m->cols;++i){
        float v=m->type==LEP_GGUF_F16?lep_half_to_f32(u16(p+2*i)):f32(p+4*i);
        if(!isfinite(v))return 0;
        out[i]=v;
    }
    return 1;
}
int lep_matvec(const lep_matrix *m,const float *x,float *y,void *scratch,size_t scratch_bytes){
    size_t stride;
    if(!x||!y||!lep_matrix_valid(m)||!row_bytes(m,&stride))return 0;
    uint8_t *q=scratch;
    const size_t needed=lep_matrix_scratch(m);
    if(needed&&(!q||scratch_bytes<needed))return 0;
    if(m->type==LEP_GGUF_Q8_0){
        for(size_t b=0;b<m->cols/32;++b)if(!lep_q8_quantize_ref_block(x+b*32,q+b*34))return 0;
    }else if(m->type==LEP_GGUF_F16){
        for(size_t i=0;i<m->cols;++i){
            uint16_t h=lep_f32_to_half(x[i]);
            if((h&0x7c00u)==0x7c00u)return 0;
            put16(q+2*i,h);
        }
    }else for(size_t i=0;i<m->cols;++i)if(!isfinite(x[i]))return 0;
    for(size_t row=0;row<m->rows;++row){
        const uint8_t *p=m->data+row*stride;double sum=0;
        if(m->type==LEP_GGUF_Q8_0)sum=lep_q8_dot_scalar(p,q,m->cols/32);
        else if(m->type==LEP_GGUF_F16)
            for(size_t i=0;i<m->cols;++i)sum+=(double)lep_half_to_f32(u16(p+2*i))*lep_half_to_f32(u16(q+2*i));
        else for(size_t i=0;i<m->cols;++i)sum+=(double)f32(p+4*i)*x[i];
        if(!isfinite(sum)||fabs(sum)>FLT_MAX)return 0;
        y[row]=(float)sum;
    }
    return 1;
}
int lep_matmul(const lep_matrix *m,const float *x,size_t batch,float *y,void *scratch,size_t scratch_bytes){
    size_t n;
    if(!x||!y||!lep_matrix_valid(m)||!batch||!mul(batch,m->cols,&n)||n>SIZE_MAX/sizeof(float)||
       !mul(batch,m->rows,&n)||n>SIZE_MAX/sizeof(float))return 0;
    for(size_t i=0;i<batch;++i)if(!lep_matvec(m,x+i*m->cols,y+i*m->rows,scratch,scratch_bytes))return 0;
    return 1;
}
int lep_rmsnorm(const float *x,const float *gamma,size_t n,float eps,float *out){
    if(!x||!gamma||!out||!n||!isfinite(eps)||eps<=0)return 0;
    double sum=0;
    for(size_t i=0;i<n;++i){if(!isfinite(x[i])||!isfinite(gamma[i]))return 0;sum+=(double)x[i]*x[i];}
    const double r=1.0/sqrt(sum/(double)n+eps);
    for(size_t i=0;i<n;++i){double v=(double)x[i]*r*gamma[i];if(!isfinite(v)||fabs(v)>FLT_MAX)return 0;out[i]=(float)v;}
    return 1;
}
float lep_silu(float x){
    double v=x;
    if(v>=0)return (float)(v/(1.0+exp(-v)));
    double e=exp(v);return (float)(v*e/(1.0+e));
}
int lep_swiglu(const float *gate,const float *up,size_t n,float *out){
    if(!gate||!up||!out||!n)return 0;
    for(size_t i=0;i<n;++i){
        if(!isfinite(gate[i])||!isfinite(up[i]))return 0;
        double v=(double)lep_silu(gate[i])*up[i];
        if(!isfinite(v)||fabs(v)>FLT_MAX)return 0;
        out[i]=(float)v;
    }
    return 1;
}
int lep_rope_neox(float *x,size_t heads,size_t d,uint32_t pos,float base){
    size_t n;if(!x||!heads||!d||d%2||!isfinite(base)||base<=0||!mul(heads,d,&n)||n>SIZE_MAX/sizeof(float))return 0;
    for(size_t i=0;i<n;++i)if(!isfinite(x[i]))return 0;
    if(!pos)return 1;
    for(size_t i=0;i<d/2;++i){
        double angle=(double)pos*pow((double)base,-2.0*(double)i/(double)d);
        double c=cos(angle),s=sin(angle);
        for(size_t h=0;h<heads;++h){
            float *a=x+h*d;double u=a[i],v=a[i+d/2];
            double p=u*c-v*s,q=u*s+v*c;
            if(!isfinite(p)||!isfinite(q)||fabs(p)>FLT_MAX||fabs(q)>FLT_MAX)return 0;
            a[i]=(float)p;a[i+d/2]=(float)q;
        }
    }
    return 1;
}
int lep_softmax(const float *x,size_t n,float *out){
    if(!x||!out||!n)return 0;
    float max=-INFINITY;
    for(size_t i=0;i<n;++i){if(isnan(x[i])||x[i]==INFINITY)return 0;if(x[i]>max)max=x[i];}
    if(max== -INFINITY)return 0;
    double sum=0;
    for(size_t i=0;i<n;++i)sum+=exp((double)x[i]-max);
    if(!(sum>0)||!isfinite(sum))return 0;
    for(size_t i=0;i<n;++i)out[i]=(float)(exp((double)x[i]-max)/sum);
    return 1;
}
int lep_gqa(const float *q,const uint16_t *k,const uint16_t *v,size_t positions,
            size_t q_heads,size_t kv_heads,size_t d,int round_f16,
            float *out,float *scratch,size_t scratch_count){
    size_t kv_stride,kv_count,q_count;
    if(!q||!k||!v||!out||!scratch||!positions||!q_heads||!kv_heads||!d||
       q_heads%kv_heads||scratch_count<positions||!mul(kv_heads,d,&kv_stride)||
       !mul(positions,kv_stride,&kv_count)||!mul(q_heads,d,&q_count)||
       kv_count>SIZE_MAX/sizeof(uint16_t)||q_count>SIZE_MAX/sizeof(float))return 0;
    const double scale=1.0/sqrt((double)d);
    const size_t group=q_heads/kv_heads;
    for(size_t i=0;i<q_count;++i)if(!isfinite(q[i]))return 0;
    for(size_t h=0;h<q_heads;++h){
        size_t kh=h/group;
        for(size_t p=0;p<positions;++p){
            const uint16_t *key=k+p*kv_stride+kh*d;
            double dot=0;
            for(size_t i=0;i<d;++i){
                float a=q[h*d+i];
                if(round_f16)a=lep_half_to_f32(lep_f32_to_half(a));
                dot+=(double)a*lep_half_to_f32(key[i]);
            }
            double score=dot*scale;
            if(!isfinite(score)||fabs(score)>FLT_MAX)return 0;
            scratch[p]=(float)score;
        }
        if(!lep_softmax(scratch,positions,scratch))return 0;
        if(round_f16)for(size_t p=0;p<positions;++p)scratch[p]=lep_half_to_f32(lep_f32_to_half(scratch[p]));
        for(size_t i=0;i<d;++i){
            double s=0;
            for(size_t p=0;p<positions;++p)s+=(double)scratch[p]*lep_half_to_f32(v[p*kv_stride+kh*d+i]);
            if(!isfinite(s)||fabs(s)>FLT_MAX)return 0;
            out[h*d+i]=(float)s;
        }
    }
    return 1;
}
