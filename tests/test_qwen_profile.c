#include "lep/qwen_profile.h"
#include <stdio.h>
#include <string.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"line %d: %s\n",__LINE__,#x);return 1;}}while(0)
int main(void){
    for(unsigned i=0;i<LEP_P_STAGES;++i){
        const char *s=lep_qwen_profile_stage_name(i);
        CHECK(s&&s[0]);
        for(unsigned j=i+1;j<LEP_P_STAGES;++j)CHECK(strcmp(s,lep_qwen_profile_stage_name(j))!=0);
    }
    CHECK(!lep_qwen_profile_stage_name(LEP_P_STAGES));
    CHECK(!lep_qwen_step_profiled(NULL,0,NULL,0,NULL));
    lep_qwen_profile prof={0};
    CHECK(!lep_qwen_step_profiled(NULL,0,NULL,0,&prof));
    CHECK(prof.steps==0&&prof.total_seconds==0);
    return 0;
}
