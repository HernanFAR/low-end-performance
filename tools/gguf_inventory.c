#include "lep/gguf.h"
#include <inttypes.h>
#include <string.h>
static void json_string(const char *s) {
    putchar('"');for(;*s;++s){if(*s=='"'||*s=='\\')putchar('\\');putchar(*s);}putchar('"');
}
int main(int argc,char **argv) {
    if(argc!=2&&argc!=3){fputs("usage: gguf_inventory FILE [--qwen06]\n",stderr);return 2;}
    if(argc==3&&strcmp(argv[2],"--qwen06"))return 2;
    FILE *f=NULL;
#ifdef _MSC_VER
    if(fopen_s(&f,argv[1],"rb")!=0)f=NULL;
#else
    f=fopen(argv[1],"rb");
#endif
    if(!f){fputs("cannot open GGUF\n",stderr);return 2;}
    lep_gguf_inventory inv;char error[256];
    int ok=lep_gguf_read(f,&inv,error,sizeof error);
    fclose(f);
    if(!ok){fprintf(stderr,"%s\n",error);return 1;}
    if(argc==3&&!lep_qwen06_validate(&inv,error,sizeof error)){fprintf(stderr,"%s\n",error);lep_gguf_free(&inv);return 1;}
    printf("{\"version\":%u,\"alignment\":%u,\"file_size\":%" PRIu64 ",\"data_offset\":%" PRIu64
           ",\"metadata_count\":%" PRIu64 ",\"tensor_count\":%" PRIu64 ",\"architecture\":",
           inv.version,inv.alignment,inv.file_size,inv.data_offset,inv.metadata_count,inv.tensor_count);
    json_string(inv.architecture);
    printf(",\"file_type\":%u,\"qwen06_validated\":%s,\"tensors\":[",inv.file_type,argc==3?"true":"false");
    for(size_t i=0;i<(size_t)inv.tensor_count;++i) {
        const lep_gguf_tensor *t=&inv.tensors[i];
        if(i)putchar(',');
        fputs("{\"name\":",stdout);json_string(t->name);
        printf(",\"type\":%u,\"dims\":[",t->type);
        for(uint32_t d=0;d<t->rank;++d){if(d)putchar(',');printf("%" PRIu64,t->dims[d]);}
        printf("],\"offset\":%" PRIu64 ",\"bytes\":%" PRIu64 "}",t->offset,t->bytes);
    }
    puts("]}");lep_gguf_free(&inv);return 0;
}
