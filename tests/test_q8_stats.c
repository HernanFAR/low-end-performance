#include "lep/q8_stats.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"line %d: %s\n",__LINE__,#x);return 1;}}while(0)
int main(void){
    lep_q8_stats *a=calloc(1,sizeof *a),*b=calloc(1,sizeof *b);
    CHECK(a&&b);
    uint8_t blocks[3*34]={0};
    blocks[34]=0;blocks[35]=0x3c; /* +1 */
    blocks[68]=0;blocks[69]=0x7c; /* infinity */
    memset(blocks+36,255,32); /* -1 */
    blocks[70]=128;blocks[71]=127;blocks[72]=1;blocks[73]=64;
    CHECK(lep_q8_signed_width(0)==0&&lep_q8_signed_width(255)==1);
    for(unsigned i=0;i<256;++i){
        int x=i<128?(int)i:(int)i-256;
        unsigned w=lep_q8_signed_width((uint8_t)i);
        CHECK(w<=8);
        if(w==0){CHECK(x==0);continue;}
        int m=1<<(w-1);CHECK(x>=-m&&x<m);
        if(w>1){m/=2;CHECK(x< -m||x>=m);}
    }
    CHECK(lep_q8_stats_add(a,blocks,3));
    CHECK(lep_q8_stats_add(b,blocks,1)&&lep_q8_stats_add(b,blocks+34,2));
    CHECK(memcmp(a,b,sizeof *a)==0&&lep_q8_stats_valid(a));
    CHECK(a->blocks==3&&a->codes[0]==60&&a->codes[255]==32&&a->codes[128]==1);
    CHECK(a->zero_scales==1&&a->nonfinite_scales==1&&a->zero_blocks==1);
    CHECK(a->widths[3][0]==1&&a->widths[3][1]==1&&a->widths[3][8]==1);
    CHECK(lep_q8_packed_bits(a,3)==3*20+32+256);
    CHECK(a->widths[0][0]==15&&a->widths[0][1]==8&&a->widths[0][8]==1);
    CHECK(lep_q8_packed_bits(a,0)==3*48+32+32);
    uint64_t h[2]={2,2};CHECK(fabs(lep_hist_entropy(h,2,4)-1.0)<1e-12);
    free(a);free(b);return 0;
}
