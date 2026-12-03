# Qwen profile r001 — predeclared profiling experiment

The profiling API is **opt-in** and accumulates per-step, per-phase and per-layer timings in seconds. It does not sample inner-loop operations nor change Q8 quantization, reductions or logits. The old `lep_qwen_step` API retains its numerical contract. A no-profile control on the same runner estimates the observer overhead.

Workload: hash-locked Qwen3-0.6B Q8 GGUF, six deterministic token IDs `[151644,872,198,9707,0,151645]`, one thread, context 128, one warmup and five AB/BA paired sequence trials; V0002 AVX2 on both sides.

Capture: 60 per-token records (30 instrumented) and 140 per-layer records, with unmodified full-logit checksums and fingerprints. All samples, layers, manifest, summary and stderr preserved in an exclusive run ID. Timed stages include embedding, all major projections, attention, norms, SwiGLU, residual operations, LM Head. Stage contributions are **wall-clock intervals**, not hardware counters.

The primary analysis ranks stages by fraction of fully profiled wall time across complete sequences. The calibration gate is median profiled/plain <=1.05. If more, profile is exploratory until the measurement mechanism is revisited. A run can pass numerical correctness yet fail the profiling overhead gate. No physical CPU inference until AL-LOW-END-01 repeats this experiment.
