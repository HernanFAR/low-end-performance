#ifndef LEP_GGUF_H
#define LEP_GGUF_H
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

enum { LEP_GGUF_F32=0, LEP_GGUF_F16=1, LEP_GGUF_Q8_0=8 };
enum { LEP_GGUF_MAX_DIMS=4, LEP_GGUF_NAME_CAP=128 };
enum lep_qwen_field {
    LEP_QWEN_H, LEP_QWEN_L, LEP_QWEN_Q_HEADS, LEP_QWEN_KV_HEADS,
    LEP_QWEN_K_DIM, LEP_QWEN_V_DIM, LEP_QWEN_FF, LEP_QWEN_CONTEXT,
    LEP_QWEN_PARAM_COUNT, LEP_QWEN_ROPE_BITS, LEP_QWEN_EPS_BITS,
    LEP_QWEN_FIELDS
};
typedef struct {
    char name[LEP_GGUF_NAME_CAP];
    uint32_t type, rank;
    uint64_t dims[LEP_GGUF_MAX_DIMS];
    uint64_t offset, bytes, elements;
} lep_gguf_tensor;
typedef struct {
    uint32_t version, alignment, file_type, fields_present;
    int has_file_type;
    uint64_t file_size, data_offset, metadata_count, tensor_count, parameter_count_derived;
    char architecture[64];
    uint64_t fields[LEP_QWEN_FIELDS];
    lep_gguf_tensor *tensors; /* sorted by relative data offset */
} lep_gguf_inventory;

/* out must be uninitialized or freed; ownership transferred only on success.
   FILE remains caller-owned. Error message optional. */
int lep_gguf_read(FILE *f, lep_gguf_inventory *out, char *error, size_t error_cap);
void lep_gguf_free(lep_gguf_inventory *inv);
const lep_gguf_tensor *lep_gguf_find(const lep_gguf_inventory *inv, const char *name);
const char *lep_qwen_field_name(unsigned i);
int lep_qwen06_validate(const lep_gguf_inventory *inv, char *error, size_t error_cap);
#endif
