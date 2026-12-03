# Qwen AVX2 — candidate V0002

Baseline V0001 is the byte-for-byte existing scalar math and scalar forward of PR #6 (`research/qwen-forward`). No source file for `lep_matvec`, `lep_q8_dot_scalar` or the scalar quantizer was changed.

Hypothesis: reuse the validated signed-INT8 AVX2 dot implementation in every Q8 matrix projection of the Qwen forward, keeping FP64 accumulation and the identical activation quantization routine. The new `lep_matvec_avx2` handles Q8; F16/F32 remain on the original scalar path. Dispatch is explicit (`LEP_QWEN_SCALAR`, `LEP_QWEN_AVX2`), and the AVX2 path requires runtime CPUID/OS support; unsupported hardware returns unavailable.

Initial tests: byte-exact logits between scalar and AVX2 on the locked six-token fixture, plus byte-exact output on synthetic Q8 matrices with widths 1024/2048/3072; failures must be conserved. Pair alternating order for at least five trials on one runner; compare per-sequence token throughput and individual steps. No physical improvement claim until tested on AL-LOW-END-01.

Known concern: this is a *minimal* dot replacement. Previous isolated GGML comparison showed our AVX2 implementation about 3.6–4.35x slower than GGML under a different arithmetic contract. The goal is to replace our scalar reference, not yet to exceed llama.cpp.

Original scalar↔llama.cpp diagnostic gate failed before AVX2; the mismatch must not be attributed to SIMD. No change to r001 gate or thresholds. Benchmark r002 is versioned separately. Source code and results are immutable per commit+run identity; no overwriting baseline evidence.
