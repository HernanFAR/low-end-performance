#include "lep/q8_avx2.h"
#include "lep/fixture.h"
#include <stdio.h>
#include <string.h>
#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)
int main(void) {
    if (!lep_cpu_avx2()) { puts("SKIP: AVX2/OS state unavailable"); return 77; }
    uint8_t xs[96*34+3], ys[96*34+5];
    uint8_t *x=xs+3, *y=ys+5;
    x[0]=y[0]=0; x[1]=y[1]=0x3c;
    for (unsigned a=0; a<256u; ++a) {
        for (unsigned b=0; b<256u; ++b) {
            memset(x+2,(int)a,32); memset(y+2,(int)b,32);
            REQUIRE(lep_q8_dot_i32(x,y)==lep_q8_dot_i32_avx2(x,y));
        }
    }
    for (unsigned i=0;i<32u;++i) {
        x[i+2]=(uint8_t)((i%2u)?128u:127u);
        y[i+2]=(uint8_t)((i%3u)?128u:255u);
    }
    REQUIRE(lep_q8_dot_i32(x,y)==lep_q8_dot_i32_avx2(x,y));
    uint32_t state=UINT32_C(0x9a17c8d3);
    for (size_t trial=0;trial<512;++trial) {
        size_t blocks=1+trial%96;
        lep_fixture(x,blocks,&state); lep_fixture(y,blocks,&state);
        for (size_t b=0;b<blocks;++b)
            REQUIRE(lep_q8_dot_i32(x+b*34,y+b*34)==lep_q8_dot_i32_avx2(x+b*34,y+b*34));
        REQUIRE(lep_q8_dot_scalar(x,y,blocks)==lep_q8_dot_avx2(x,y,blocks));
    }
    REQUIRE(lep_q8_dot_avx2(NULL,NULL,0)==0.0);
    puts("AVX2 full signed-domain exhaustive pairs + alternating + 512 unaligned trials: pass");
    return 0;
}
