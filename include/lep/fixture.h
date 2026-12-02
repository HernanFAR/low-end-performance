#ifndef LEP_FIXTURE_H
#define LEP_FIXTURE_H
#include <stddef.h>
#include <stdint.h>
uint32_t lep_random(uint32_t *state);
void lep_fixture(uint8_t *p, size_t blocks, uint32_t *state);
uint64_t lep_fixture_hash(const uint8_t *p, size_t bytes, uint64_t prior);
#define LEP_FNV_OFFSET UINT64_C(14695981039346656037)
#endif
