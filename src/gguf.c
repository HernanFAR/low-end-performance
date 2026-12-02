#if !defined(_WIN32)
#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L
#endif
#include "lep/gguf.h"
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32)
#include <sys/types.h>
#endif

enum { MAX_TENSORS=4096, MAX_METADATA=65536, MAX_ARRAY=10000000 };
enum { KV_U8=0, KV_I8=1, KV_U16=2, KV_I16=3, KV_U32=4, KV_I32=5,
       KV_F32=6, KV_BOOL=7, KV_STRING=8, KV_ARRAY=9, KV_U64=10, KV_I64=11, KV_F64=12 };
typedef struct {
    FILE *f;
    uint64_t pos,size;
    char *error;
    size_t error_cap;
} reader;

static int fail(reader *r,const char *reason) {
    if(r->error&&r->error_cap)
        (void)snprintf(r->error,r->error_cap,"%s at offset %" PRIu64,reason,r->pos);
    return 0;
}
static int seek64(FILE *f,int64_t offset,int whence) {
#ifdef _WIN32
    return _fseeki64(f,offset,whence)==0;
#else
    return fseeko(f,(off_t)offset,whence)==0;
#endif
}
static int64_t tell64(FILE *f) {
#ifdef _WIN32
    return _ftelli64(f);
#else
    return (int64_t)ftello(f);
#endif
}
static int rd(reader *r,void *p,size_t n) {
    if((uint64_t)n>r->size-r->pos)return fail(r,"truncated field");
    if(n&&fread(p,1,n,r->f)!=n)return fail(r,"read failure");
    r->pos+=(uint64_t)n;return 1;
}
static int skip(reader *r,uint64_t n) {
    if(n>r->size-r->pos)return fail(r,"truncated value");
    if(!seek64(r->f,(int64_t)(r->pos+n),SEEK_SET))return fail(r,"seek failure");
    r->pos+=n;return 1;
}
static int u32(reader *r,uint32_t *v) {
    uint8_t b[4];if(!rd(r,b,4))return 0;
    *v=(uint32_t)b[0]|((uint32_t)b[1]<<8)|((uint32_t)b[2]<<16)|((uint32_t)b[3]<<24);return 1;
}
static int u64(reader *r,uint64_t *v) {
    uint8_t b[8];if(!rd(r,b,8))return 0;
    *v=0;for(unsigned i=0;i<8;++i)*v|=(uint64_t)b[i]<<(8u*i);return 1;
}
static int ident(reader *r,char *out,size_t cap) {
    uint64_t n;if(!u64(r,&n))return 0;
    if(!n||n>=(uint64_t)cap)return fail(r,"invalid identifier length");
    if(!rd(r,out,(size_t)n))return 0;
    for(size_t i=0;i<(size_t)n;++i)
        if((unsigned char)out[i]<32u||(unsigned char)out[i]>126u)
            return fail(r,"identifier outside supported ASCII subset");
    out[(size_t)n]=0;return 1;
}
static int skip_string(reader *r) {
    uint64_t n;return u64(r,&n)&&skip(r,n);
}
static uint64_t kv_size(uint32_t type) {
    switch(type) {
        case KV_U8:case KV_I8:case KV_BOOL:return 1;
        case KV_U16:case KV_I16:return 2;
        case KV_U32:case KV_I32:case KV_F32:return 4;
        case KV_U64:case KV_I64:case KV_F64:return 8;
        default:return 0;
    }
}
static int skip_value(reader *r,uint32_t type) {
    uint64_t width=kv_size(type);
    if(width)return skip(r,width);
    if(type==KV_STRING)return skip_string(r);
    if(type!=KV_ARRAY)return fail(r,"unknown metadata value type");
    uint32_t elem;uint64_t count;
    if(!u32(r,&elem)||!u64(r,&count))return 0;
    if(count>MAX_ARRAY)return fail(r,"array element limit");
    width=kv_size(elem);
    if(width) {
        if(count>UINT64_MAX/width)return fail(r,"array overflow");
        return skip(r,count*width);
    }
    if(elem!=KV_STRING)return fail(r,"unsupported array element type");
    if(count>(r->size-r->pos)/8)return fail(r,"truncated string array");
    for(uint64_t i=0;i<count;++i)if(!skip_string(r))return 0;
    return 1;
}
static int read_uint(reader *r,uint32_t type,uint64_t *v) {
    if(type==KV_U64)return u64(r,v);
    if(type==KV_U32){uint32_t x;if(!u32(r,&x))return 0;*v=x;return 1;}
    return fail(r,"unexpected unsigned metadata type");
}
static const char *const fields[LEP_QWEN_FIELDS]={
    "qwen3.embedding_length","qwen3.block_count","qwen3.attention.head_count",
    "qwen3.attention.head_count_kv","qwen3.attention.key_length","qwen3.attention.value_length",
    "qwen3.feed_forward_length","qwen3.context_length","general.parameter_count",
    "qwen3.rope.freq_base","qwen3.attention.layer_norm_rms_epsilon"
};
const char *lep_qwen_field_name(unsigned i) {
    return i<LEP_QWEN_FIELDS?fields[i]:NULL;
}
static int read_metadata(reader *r,lep_gguf_inventory *inv) {
    int has_alignment=0;
    for(uint64_t i=0;i<inv->metadata_count;++i) {
        char key[1024];uint32_t type;
        if(!ident(r,key,sizeof key)||!u32(r,&type))return 0;
        if(strcmp(key,"general.alignment")==0) {
            if(has_alignment||type!=KV_U32)return fail(r,"duplicate/invalid alignment metadata");
            if(!u32(r,&inv->alignment))return 0;
            uint32_t a=inv->alignment;
            if(!a||a>1048576u||(a&(a-1u)))return fail(r,"invalid alignment");
            has_alignment=1;continue;
        }
        if(strcmp(key,"general.architecture")==0) {
            if(inv->architecture[0]||type!=KV_STRING)return fail(r,"duplicate/invalid architecture");
            if(!ident(r,inv->architecture,sizeof inv->architecture))return 0;
            continue;
        }
        if(strcmp(key,"general.file_type")==0) {
            if(inv->has_file_type||type!=KV_U32)return fail(r,"duplicate/invalid file_type");
            if(!u32(r,&inv->file_type))return 0;
            inv->has_file_type=1;continue;
        }
        int found=0;
        for(unsigned j=0;j<LEP_QWEN_FIELDS;++j)if(strcmp(key,fields[j])==0) {
            uint32_t mask=UINT32_C(1)<<j;
            if(inv->fields_present&mask)return fail(r,"duplicate selected metadata key");
            if(j==LEP_QWEN_ROPE_BITS||j==LEP_QWEN_EPS_BITS) {
                uint32_t x;
                if(type!=KV_F32)return fail(r,"invalid float metadata type");
                if(!u32(r,&x))return 0;
                inv->fields[j]=x;
            }else if(!read_uint(r,type,&inv->fields[j]))return 0;
            inv->fields_present|=mask;found=1;break;
        }
        if(!found&&!skip_value(r,type))return 0;
    }
    return 1;
}
static int tensor_size(reader *r,lep_gguf_tensor *t) {
    uint64_t block,width;
    switch(t->type) {
        case LEP_GGUF_F32:block=1;width=4;break;
        case LEP_GGUF_F16:block=1;width=2;break;
        case LEP_GGUF_Q8_0:block=32;width=34;break;
        default:return fail(r,"unsupported tensor type");
    }
    if(t->dims[0]%block)return fail(r,"row not block aligned");
    uint64_t n=t->dims[0]/block;
    for(uint32_t i=1;i<t->rank;++i) {
        if(n>UINT64_MAX/t->dims[i])return fail(r,"tensor element overflow");
        n*=t->dims[i];
    }
    if(n>UINT64_MAX/width||n>UINT64_MAX/block)return fail(r,"tensor byte/element overflow");
    t->bytes=n*width;t->elements=n*block;return 1;
}
static int by_offset(const void *a,const void *b) {
    uint64_t x=((const lep_gguf_tensor *)a)->offset,y=((const lep_gguf_tensor *)b)->offset;
    return x<y?-1:x>y?1:0;
}
void lep_gguf_free(lep_gguf_inventory *inv) {
    if(inv){free(inv->tensors);memset(inv,0,sizeof *inv);}
}
int lep_gguf_read(FILE *f,lep_gguf_inventory *out,char *error,size_t cap) {
    if(!out)return 0;
    memset(out,0,sizeof *out);
    reader r={f,0,0,error,cap};
    if(error&&cap)error[0]=0;
    if(!f||!seek64(f,0,SEEK_END))return fail(&r,"seekable input required");
    int64_t size=tell64(f);
    if(size<0||!seek64(f,0,SEEK_SET))return fail(&r,"file size/rewind failure");
    r.size=(uint64_t)size;out->file_size=r.size;out->alignment=32;
    uint8_t magic[4];
    if(!rd(&r,magic,4))goto bad;
    if(memcmp(magic,"GGUF",4)){fail(&r,"unsupported magic/endian");goto bad;}
    if(!u32(&r,&out->version))goto bad;
    if(out->version!=3){fail(&r,"unsupported GGUF version");goto bad;}
    if(!u64(&r,&out->tensor_count)||!u64(&r,&out->metadata_count))goto bad;
    if(out->tensor_count>MAX_TENSORS||out->metadata_count>MAX_METADATA){fail(&r,"table limit");goto bad;}
    if(!read_metadata(&r,out))goto bad;
    if(out->tensor_count) {
        out->tensors=calloc((size_t)out->tensor_count,sizeof *out->tensors);
        if(!out->tensors){fail(&r,"allocation failed");goto bad;}
    }
    for(size_t i=0;i<(size_t)out->tensor_count;++i) {
        lep_gguf_tensor *t=&out->tensors[i];
        if(!ident(&r,t->name,sizeof t->name)||!u32(&r,&t->rank))goto bad;
        if(!t->rank||t->rank>LEP_GGUF_MAX_DIMS){fail(&r,"invalid rank");goto bad;}
        for(uint32_t d=0;d<t->rank;++d) {
            if(!u64(&r,&t->dims[d]))goto bad;
            if(!t->dims[d]||t->dims[d]>INT64_MAX){fail(&r,"invalid dimension");goto bad;}
        }
        if(!u32(&r,&t->type)||!u64(&r,&t->offset)||!tensor_size(&r,t))goto bad;
        if(t->elements>UINT64_MAX-out->parameter_count_derived){fail(&r,"parameter count overflow");goto bad;}
        out->parameter_count_derived+=t->elements;
        if(t->offset%out->alignment){fail(&r,"unaligned tensor offset");goto bad;}
        for(size_t j=0;j<i;++j)if(!strcmp(out->tensors[j].name,t->name)){fail(&r,"duplicate tensor name");goto bad;}
    }
    uint64_t padding=out->tensor_count?((out->alignment-r.pos%out->alignment)%out->alignment):0;
    if(!skip(&r,padding))goto bad;
    out->data_offset=r.pos;
    if(out->tensor_count)qsort(out->tensors,(size_t)out->tensor_count,sizeof *out->tensors,by_offset);
    uint64_t end=0,avail=r.size-r.pos;
    for(size_t i=0;i<(size_t)out->tensor_count;++i) {
        const lep_gguf_tensor *t=&out->tensors[i];
        if(t->offset<end||t->offset>avail||t->bytes>avail-t->offset){fail(&r,"overlapping/out-of-bounds tensor");goto bad;}
        end=t->offset+t->bytes;
    }
    return 1;
bad:
    lep_gguf_free(out);return 0;
}
const lep_gguf_tensor *lep_gguf_find(const lep_gguf_inventory *inv,const char *name) {
    if(!inv||!name)return NULL;
    for(size_t i=0;i<(size_t)inv->tensor_count;++i)
        if(!strcmp(inv->tensors[i].name,name))return &inv->tensors[i];
    return NULL;
}
