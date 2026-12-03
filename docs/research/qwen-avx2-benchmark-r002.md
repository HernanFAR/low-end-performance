# Paired full-model Qwen experiment r002

- New benchmark, not a replacement for `qwen-forward/r001`. Same locked Q8 model and deterministic token IDs `[151644,872,198,9707,0,151645]`. Both backends run through the same frozen scalar transformer operations except Q8 MatVec.
- Single mapped model, independent contexts and KV caches, 128 context positions; no sampling, whole logits output.
- Warmup: one sequence per backend. Measurement: 5 AB/BA alternating pairs (AB, BA, AB, BA, AB). Six per-token wall measurements per backend and pair. No model load or memory allocation during timings.
- Correctness: full 151936 FP32 logits must match byte-for-byte after each token. Compare FNV64 fingerprints and checksums; synthetic matvec contract verifies independently. FNV is not a cryptographic provenance hash.
- Performance gate predeclared: at least 4/5 pairs faster and median paired whole-sequence speedup ≥1.05x. Underlying raw seconds remain archived. Failure is informative, never overwrite run.
- Only same-runner comparisons are valid. The CI runner cannot demonstrate physical speedup on AL-LOW-END-01. Existing comparison against llama.cpp uses separate protocol and must remain qualified.
- Experimental status before execution; record run IDs, source commit, model SHA and diagnostic status.
