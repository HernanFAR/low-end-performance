#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>
static volatile uint64_t sink;
static double now(void){LARGE_INTEGER t,f; if(!QueryPerformanceCounter(&t)||!QueryPerformanceFrequency(&f))abort();return (double)t.QuadPart/(double)f.QuadPart;}
static uint32_t rnd(uint32_t *s){uint32_t x=*s;x^=x<<13;x^=x>>17;x^=x<<5;return *s=x;}
__declspec(noinline) static uint64_t scan(const uint64_t *p,size_t n){uint64_t a=0,b=0,c=0,d=0;for(size_t i=0;i<n;i+=4){a+=p[i];b+=p[i+1];c+=p[i+2];d+=p[i+3];}return a+b+c+d;}
__declspec(noinline) static uint32_t chase(const uint64_t *p,uint32_t start,size_t n){for(size_t i=0;i<n;++i)start=(uint32_t)p[(size_t)start*8];return start;}
int main(void){
 const size_t sizes[]={16384,131072,2097152,134217728};
 for(unsigned k=0;k<4;++k){
 size_t bytes=sizes[k],n=bytes/8,lines=bytes/64,passes=134217728/bytes,steps=lines>1048576?lines:1048576;
 uint64_t *p=malloc(bytes);uint32_t *order=malloc(lines*sizeof *order);
 if(!p||!order){free(p);free(order);return 1;}
 for(size_t i=0;i<n;++i)p[i]=(uint64_t)i+1;
 sink=scan(p,n);
 for(unsigned r=0;r<5;++r){uint64_t sum=0;double t=now();for(size_t j=0;j<passes;++j){sum+=scan(p,n);sink=sum;}double dt=now()-t;if(dt<=0)return 2;
 printf("{\"kind\":\"read\",\"bytes\":%zu,\"sample\":%u,\"logical_bytes\":%zu,\"seconds\":%.17g,\"checksum\":%llu}\n",bytes,r,bytes*passes,dt,(unsigned long long)sum);}
 for(size_t i=0;i<lines;++i)order[i]=(uint32_t)i;
 uint32_t state=0x897abcdeu;
 for(size_t i=lines-1;i>0;--i){size_t j=rnd(&state)%(i+1);uint32_t t=order[i];order[i]=order[j];order[j]=t;}
 for(size_t i=0;i<lines;++i)p[(size_t)order[i]*8]=order[(i+1)%lines];
 sink=chase(p,0,lines);
 for(unsigned r=0;r<5;++r){double t=now();uint32_t v=chase(p,0,steps);double dt=now()-t;sink=v;if(dt<=0)return 2;printf("{\"kind\":\"chase\",\"bytes\":%zu,\"sample\":%u,\"loads\":%zu,\"seconds\":%.17g,\"checksum\":%u}\n",bytes,r,steps,dt,v);}
 free(order);free(p);fflush(stdout);}
 return 0;
}
