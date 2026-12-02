#include "lep/gguf.h"
#include <stdlib.h>
#include <string.h>
#define REQUIRE(x) do { if(!(x)){fprintf(stderr,"FAIL %s:%d: %s\n",__FILE__,__LINE__,#x);return 1;} } while(0)
static void bytes(FILE *f,const void *p,size_t n){if(fwrite(p,1,n,f)!=n)abort();}
static void le(FILE *f,uint64_t x,unsigned n){for(unsigned i=0;i<n;++i)if(fputc((int)((x>>(8u*i))&255u),f)==EOF)abort();}
static void str(FILE *f,const char *s){size_t n=strlen(s);le(f,n,8);bytes(f,s,n);}
static FILE *temp(void) {
    FILE *f=NULL;
#ifdef _MSC_VER
    if(tmpfile_s(&f)!=0)f=NULL;
#else
    f=tmpfile();
#endif
    if(!f)abort();
    return f;
}
enum { GOOD,TRUNCATED,DUPLICATE,OVERLAP,ALIGNMENT,TYPE,VERSION,RANK,OVERFLOW,ARRAY_LIMIT,LENGTH,ROW };
static FILE *fixture(int mode) {
    FILE *f=temp();
    bytes(f,"GGUF",4);le(f,mode==VERSION?2u:3u,4);le(f,2,8);le(f,3,8);
    str(f,"general.alignment");le(f,4,4);le(f,mode==ALIGNMENT?3u:32u,4);
    str(f,"general.architecture");le(f,8,4);str(f,"qwen3");
    str(f,"tokenizer.ggml.tokens");le(f,9,4);le(f,8,4);
    le(f,mode==ARRAY_LIMIT?UINT64_MAX:2u,8);str(f,"one");str(f,"two");
    if(mode==LENGTH)le(f,UINT64_MAX,8);else str(f,"a");
    le(f,mode==RANK?5u:2u,4);
    le(f,mode==ROW?31u:mode==OVERFLOW?(uint64_t)INT64_MAX-31u:32u,8);
    le(f,mode==OVERFLOW?UINT64_C(10000000):1u,8);
    le(f,mode==TYPE?99u:8u,4);le(f,0,8);
    str(f,mode==DUPLICATE?"a":"b");le(f,1,4);le(f,4,8);le(f,1,4);le(f,mode==OVERLAP?32u:64u,8);
    long pos=ftell(f);if(pos<0)abort();
    while(pos%32){le(f,0,1);++pos;}
    for(unsigned i=0;i<(mode==TRUNCATED?70u:72u);++i)le(f,0,1);
    if(fflush(f))abort();
    return f;
}
static void set_tensor(lep_gguf_tensor *t,const char *name,uint32_t type,uint64_t a,uint64_t b) {
    (void)snprintf(t->name,sizeof t->name,"%s",name);
    t->type=type;t->rank=b?2u:1u;t->dims[0]=a;t->dims[1]=b;
}
static int qwen_fixture(void) {
    lep_gguf_inventory inv={0};
    inv.tensor_count=311;inv.has_file_type=1;inv.file_type=7;inv.parameter_count_derived=751632384;
    (void)snprintf(inv.architecture,sizeof inv.architecture,"qwen3");
    inv.fields_present=(UINT32_C(1)<<LEP_QWEN_FIELDS)-1u;
    const uint64_t f[]={1024,28,16,8,128,128,3072,40960,751632384,0x49742400,0x358637bd};
    memcpy(inv.fields,f,sizeof f);
    inv.tensors=calloc(311,sizeof *inv.tensors);REQUIRE(inv.tensors!=NULL);
    set_tensor(inv.tensors,"output_norm.weight",0,1024,0);
    set_tensor(inv.tensors+1,"output.weight",8,1024,151936);
    set_tensor(inv.tensors+2,"token_embd.weight",8,1024,151936);
    size_t k=3;
    for(unsigned i=0;i<28;++i) {
        const char *names[]={"attn_norm.weight","attn_q_norm.weight","attn_k_norm.weight","ffn_norm.weight",
            "attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight","ffn_gate.weight","ffn_up.weight","ffn_down.weight"};
        const uint64_t a[]={1024,128,128,1024,1024,1024,1024,2048,1024,1024,3072};
        const uint64_t b[]={0,0,0,0,2048,1024,1024,1024,3072,3072,1024};
        for(unsigned j=0;j<11;++j) {
            char name[128];(void)snprintf(name,sizeof name,"blk.%u.%s",i,names[j]);
            set_tensor(inv.tensors+k++,name,j<4?0u:j==6?1u:8u,a[j],b[j]);
        }
    }
    char e[256];
    REQUIRE(k==311&&lep_qwen06_validate(&inv,e,sizeof e));
    inv.fields_present&=~(UINT32_C(1)<<LEP_QWEN_PARAM_COUNT);
    REQUIRE(lep_qwen06_validate(&inv,e,sizeof e));
    inv.fields_present|=UINT32_C(1)<<LEP_QWEN_PARAM_COUNT;
    inv.fields[LEP_QWEN_PARAM_COUNT]=1;REQUIRE(!lep_qwen06_validate(&inv,e,sizeof e));
    inv.fields[LEP_QWEN_PARAM_COUNT]=751632384;
    inv.parameter_count_derived=1;REQUIRE(!lep_qwen06_validate(&inv,e,sizeof e));
    inv.parameter_count_derived=751632384;
    inv.tensors[310].dims[0]=3071;
    REQUIRE(!lep_qwen06_validate(&inv,e,sizeof e));
    inv.tensors[310].dims[0]=3072;
    inv.fields[LEP_QWEN_L]=27;REQUIRE(!lep_qwen06_validate(&inv,e,sizeof e));
    inv.fields[LEP_QWEN_L]=28;
    inv.file_type=1;
    for(size_t i=0;i<311;++i)if(inv.tensors[i].type==8)inv.tensors[i].type=1;
    REQUIRE(lep_qwen06_validate(&inv,e,sizeof e));
    lep_gguf_free(&inv);return 0;
}
int main(void) {
    char err[256];lep_gguf_inventory inv;FILE *f=fixture(GOOD);
    REQUIRE(lep_gguf_read(f,&inv,err,sizeof err));fclose(f);
    REQUIRE(inv.tensor_count==2&&inv.metadata_count==3&&inv.data_offset%32==0&&inv.parameter_count_derived==36);
    REQUIRE(lep_gguf_find(&inv,"a")->bytes==34&&lep_gguf_find(&inv,"b")->bytes==8);
    REQUIRE(!lep_qwen06_validate(&inv,err,sizeof err));lep_gguf_free(&inv);
    for(int mode=TRUNCATED;mode<=ROW;++mode) {
        f=fixture(mode);int ok=lep_gguf_read(f,&inv,err,sizeof err);fclose(f);
        if(ok){lep_gguf_free(&inv);fprintf(stderr,"bad fixture accepted: %d\n",mode);return 1;}
        REQUIRE(err[0]&&inv.tensors==NULL);
    }
    REQUIRE(qwen_fixture()==0);
    puts("GGUF: valid fixture, 11 malformed variants, 311-tensor Qwen Q8/F16 shape oracle");
    return 0;
}
