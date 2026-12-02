#define COBJMACROS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dxgi.h>
#include <d3d11.h>
#include <stdio.h>
#include <stdint.h>
typedef int (WINAPI *cl_platforms)(unsigned,void **,unsigned *);
typedef int (WINAPI *cl_info)(void *,unsigned,size_t,void *,size_t *);
typedef int (WINAPI *cl_devices)(void *,uint64_t,unsigned,void **,unsigned *);
int main(void){
 IDXGIFactory1 *factory=NULL;
 HRESULT hr=CreateDXGIFactory1(&IID_IDXGIFactory1,(void **)&factory);
 printf("DXGI factory HRESULT=0x%08lx\n",(unsigned long)hr);
 if(SUCCEEDED(hr)){
 for(UINT i=0;i<32;++i){IDXGIAdapter1 *a=NULL;if(IDXGIFactory1_EnumAdapters1(factory,i,&a)!=S_OK)break;
 DXGI_ADAPTER_DESC1 d; if(SUCCEEDED(IDXGIAdapter1_GetDesc1(a,&d))){
 printf("adapter %u: %ls vendor=%04x device=%04x dedicated=%llu shared=%llu\n",i,d.Description,d.VendorId,d.DeviceId,(unsigned long long)d.DedicatedVideoMemory,(unsigned long long)d.SharedSystemMemory);
 ID3D11Device *dev=NULL;D3D_FEATURE_LEVEL level;ID3D11DeviceContext *ctx=NULL;
 D3D_FEATURE_LEVEL levels[]={D3D_FEATURE_LEVEL_11_1,D3D_FEATURE_LEVEL_11_0,D3D_FEATURE_LEVEL_10_1,D3D_FEATURE_LEVEL_10_0};
 hr=D3D11CreateDevice((IDXGIAdapter *)a,D3D_DRIVER_TYPE_UNKNOWN,NULL,0,levels,4,D3D11_SDK_VERSION,&dev,&level,&ctx);
 printf("D3D11 HRESULT=0x%08lx",(unsigned long)hr);if(SUCCEEDED(hr)){printf(" feature_level=0x%x",(unsigned)level);D3D11_FEATURE_DATA_DOUBLES dbl={0};if(SUCCEEDED(ID3D11Device_CheckFeatureSupport(dev,D3D11_FEATURE_DOUBLES,&dbl,sizeof dbl)))printf(" fp64=%d",dbl.DoublePrecisionFloatShaderOps);ID3D11DeviceContext_Release(ctx);ID3D11Device_Release(dev);}puts("");}
 IDXGIAdapter1_Release(a);}IDXGIFactory1_Release(factory);}
 HMODULE vk=LoadLibraryExW(L"vulkan-1.dll",NULL,LOAD_LIBRARY_SEARCH_SYSTEM32);printf("Vulkan system loader=%s\n",vk?"present":"absent");if(vk)FreeLibrary(vk);
 HMODULE cl=LoadLibraryExW(L"OpenCL.dll",NULL,LOAD_LIBRARY_SEARCH_SYSTEM32);printf("OpenCL system loader=%s\n",cl?"present":"absent");
 if(cl){
 cl_platforms platforms=(cl_platforms)(void *)GetProcAddress(cl,"clGetPlatformIDs");
 cl_info pi=(cl_info)(void *)GetProcAddress(cl,"clGetPlatformInfo");
 cl_info di=(cl_info)(void *)GetProcAddress(cl,"clGetDeviceInfo");
 cl_devices devices=(cl_devices)(void *)GetProcAddress(cl,"clGetDeviceIDs");
 void *ps[16];unsigned np=0;
 if(platforms&&pi&&di&&devices&&platforms(16,ps,&np)==0){for(unsigned i=0;i<np&&i<16;++i){
 char buf[8192]={0};if(pi(ps[i],0x0902,sizeof buf,buf,NULL)==0)printf("CL platform: %s\n",buf);
 void *ds[32];unsigned nd=0;if(devices(ps[i],0xffffffffu,32,ds,&nd)!=0)continue;
 for(unsigned j=0;j<nd&&j<32;++j){const unsigned fields[]={0x102b,0x102d,0x102f,0x1030,0x103d};const char *names[]={"name","driver","version","extensions","OpenCL C"};
 for(unsigned k=0;k<5;++k){buf[0]=0;if(di(ds[j],fields[k],sizeof buf,buf,NULL)==0)printf("CL %s: %s\n",names[k],buf);}
 unsigned units=0;uint64_t mem=0; if(di(ds[j],0x1002,sizeof units,&units,NULL)==0)printf("CL compute_units=%u\n",units);if(di(ds[j],0x101f,sizeof mem,&mem,NULL)==0)printf("CL global_memory=%llu\n",(unsigned long long)mem);
 }}}FreeLibrary(cl);}
 return 0;
}
