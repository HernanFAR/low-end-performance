#ifndef LEP_Q8_STATS_H
#define LEP_Q8_STATS_H
#include <stddef.h>
#include <stdint.h>
typedef struct {
    uint64_t blocks;
    uint64_t codes[256];
    uint64_t scale_exponents[32];
    uint64_t scale_bits[65536];
    uint64_t widths[4][9]; /* group sizes 4, 8, 16, 32 */
    uint64_t zero_scales, nonfinite_scales, zero_blocks;
} lep_q8_stats;
unsigned lep_q8_signed_width(uint8_t code);
int lep_q8_stats_add(lep_q8_stats *s,const uint8_t *blocks,size_t count);
int lep_q8_stats_valid(const lep_q8_stats *s);
double lep_hist_entropy(const uint64_t *hist,size_t n,uint64_t count);
uint64_t lep_q8_packed_bits(const lep_q8_stats *s,unsigned group_index);
#endif
