#if !defined(_WIN32)
#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L
#endif
#include "lep/gguf.h"
#include "lep/q8_stats.h"
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32)
#include <sys/types.h>
#endif
#define P64 "%" PRIu64
static FILE *open_file(const char *path){
#ifdef _MSC_VER
    FILE *f=NULL;if(fopen_s(&f,path,"rb")!=0)return NULL;return f;
#else
    return fopen(path,"rb");
#endif
}
static int seek(FILE *f,uint64_t pos){
    if(pos>INT64_MAX)return 0;
#ifdef _WIN32
    return _fseeki64(f,(int64_t)pos,SEEK_SET)==0;
#else
    return fseeko(f,(off_t)pos,SEEK_SET)==0;
#endif
}
static void str(const char *s){
    putchar('"');for(;*s;++s){if(*s=='"'||*s=='\\')putchar('\\');putchar(*s);}putchar('"');
}
static void hist(const uint64_t *v,size_t n){
    putchar('[');for(size_t i=0;i<n;++i){if(i)putchar(',');printf(P64,v[i]);}putchar(']');
}
static void report(const lep_q8_stats *s,int full){
    printf("{\"blocks\":" P64 ",\"zero_codes\":" P64 ",\"minus128\":" P64
           ",\"zero_scales\":" P64 ",\"nonfinite_scales\":" P64 ",\"zero_blocks\":" P64
           ",\"code_entropy\":%.9g,\"scale_entropy\":%.9g,\"packed_bits\":[",
           s->blocks,s->codes[0],s->codes[128],s->zero_scales,s->nonfinite_scales,s->zero_blocks,
           lep_hist_entropy(s->codes,256,s->blocks*32),lep_hist_entropy(s->scale_bits,65536,s->blocks));
    for(unsigned i=0;i<4;++i){if(i)putchar(',');printf(P64,lep_q8_packed_bits(s,i));}
    putchar(']');
    if(full){
        fputs(",\"code_hist\":",stdout);hist(s->codes,256);
        fputs(",\"scale_exponents\":",stdout);hist(s->scale_exponents,32);
        fputs(",\"width_hist\":[",stdout);
        for(unsigned i=0;i<4;++i){if(i)putchar(',');hist(s->widths[i],9);}putchar(']');
    }
    putchar('}');
}
static int scan(FILE *f,uint64_t off,uint64_t bytes,lep_q8_stats *one,lep_q8_stats *all,uint8_t *buf,size_t cap){
    if(bytes%34||!seek(f,off))return 0;
    uint64_t left=bytes/34;
    while(left){
        size_t n=left>(uint64_t)cap?cap:(size_t)left;
        if(fread(buf,34,n,f)!=n||!lep_q8_stats_add(one,buf,n)||!lep_q8_stats_add(all,buf,n))return 0;
        left-=n;
    }
    return lep_q8_stats_valid(one);
}
static int compare(FILE *a,FILE *b,uint64_t x,uint64_t y,uint64_t n,uint8_t *buf,uint8_t *other,size_t cap,uint64_t *diff){
    *diff=0;if(!seek(a,x)||!seek(b,y))return 0;
    while(n){
        size_t k=n>(uint64_t)cap?cap:(size_t)n;
        if(fread(buf,1,k,a)!=k||fread(other,1,k,b)!=k)return 0;
        if(memcmp(buf,other,k))for(size_t i=0;i<k;++i)if(buf[i]!=other[i])++*diff;
        n-=k;
    }return 1;
}
int main(int argc,char **argv){
    if(argc!=2){fputs("usage: q8_distribution FILE\n",stderr);return 2;}
    FILE *f=open_file(argv[1]),*g=open_file(argv[1]);
    lep_gguf_inventory inv={0};char error[256]={0};
    lep_q8_stats *one=calloc(1,sizeof *one),*all=calloc(1,sizeof *all);
    const size_t chunk=8192, cap=chunk*34;
    uint8_t *buf=malloc(cap),*other=malloc(cap);
    int rc=1;
    if(!f||!g||!one||!all||!buf||!other){fputs("allocation/open failure\n",stderr);goto done;}
    if(!lep_gguf_read(f,&inv,error,sizeof error)||!lep_qwen06_validate(&inv,error,sizeof error)||inv.file_type!=7){
        fprintf(stderr,"not locked Q8 structure: %s\n",error);goto done;
    }
    const lep_gguf_tensor *emb=lep_gguf_find(&inv,"token_embd.weight"),*out=lep_gguf_find(&inv,"output.weight");
    uint64_t diff=0;
    if(!emb||!out||emb->type!=out->type||emb->bytes!=out->bytes||
       !compare(f,g,inv.data_offset+emb->offset,inv.data_offset+out->offset,emb->bytes,buf,other,cap,&diff)){
        fputs("embedding comparison failed\n",stderr);goto done;
    }
    printf("{\"schema\":\"lep.q8-distribution.v1\",\"group_sizes\":[4,8,16,32],\"embedding_output_compared_bytes\":" P64
           ",\"embedding_output_different_bytes\":" P64 ",\"tensors\":[",emb->bytes,diff);
    unsigned n=0;uint64_t total=0;
    for(uint64_t i=0;i<inv.tensor_count;++i){
        const lep_gguf_tensor *t=&inv.tensors[i];if(t->type!=LEP_GGUF_Q8_0)continue;
        memset(one,0,sizeof *one);
        if(!scan(f,inv.data_offset+t->offset,t->bytes,one,all,buf,chunk)){fputs("scan failed\n",stderr);goto done;}
        total+=t->bytes;
        if(n++)putchar(',');
        fputs("{\"name\":",stdout);str(t->name);fputs(",\"stats\":",stdout);report(one,0);putchar('}');
    }
    if(!lep_q8_stats_valid(all)||all->blocks*34!=total||n!=170){fputs("aggregate invariant failed\n",stderr);goto done;}
    printf("],\"q8_tensor_count\":%u,\"q8_bytes\":" P64 ",\"aggregate\":",n,total);report(all,1);puts("}");
    rc=ferror(stdout)?1:0;
done:
    if(f)fclose(f);
    if(g)fclose(g);
    lep_gguf_free(&inv);free(one);free(all);free(buf);free(other);return rc;
}
