#include "lep/q8_avx2.h"
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
int lep_cpu_avx2(void) {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return 0;
    __cpuid(r, 1);
    const unsigned needed = (1u << 27) | (1u << 28);
    if (((unsigned)r[2] & needed) != needed || (_xgetbv(0) & 6u) != 6u) return 0;
    __cpuidex(r, 7, 0);
    return ((unsigned)r[1] & (1u << 5)) != 0;
}
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
int lep_cpu_avx2(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
}
#else
int lep_cpu_avx2(void) { return 0; }
#endif

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
int lep_cpu_f16c(void) {
    int r[4];
    __cpuid(r,1);
    return lep_cpu_avx2() && (((unsigned)r[2]&(1u<<29))!=0);
}
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
int lep_cpu_f16c(void) {
    __builtin_cpu_init();
    return lep_cpu_avx2() && __builtin_cpu_supports("f16c")!=0;
}
#else
int lep_cpu_f16c(void){return 0;}
#endif
