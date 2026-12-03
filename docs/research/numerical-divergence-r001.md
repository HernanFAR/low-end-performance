# Qwen3-0.6B numerical differential: negative r001, investigation handoff

**Reference:** locked llama.cpp b12734 (`52f6e0247a5a7b0aecaa8e70ac128f6942899c4c`) vs independent scalar C Qwen forward, same real Q8 GGUF SHA256 `31db9797248620627b127c47c75caa76ec2ce9b7de9dc0f2faca02ba59615818`. Source: `results/qwen-differential/r001/ci-46917461453-1-diff/samples.jsonl`; 174 intermediate outputs + 6 logits records + 1 gate record.

## Observed per-position results

| Position | First hidden record over 3% relative L2 | Maximum hidden relative L2 | Logit RMSE | Top-1 |
|---:|---|---:|---:|---|
| 0 | none | 1.153% (layer 1) | 0.00824 | same |
| 1 | layer 27 | 4.700% (normalization 28) | 0.15705 | same |
| 2 | normalization 28 | 3.152% | 0.09458 | same |
| 3 | none | 1.647% | 0.05309 | same |
| 4 | none | 2.352% | 0.06836 | same |
| 5 | layer 27 | 3.086% | 0.11411 | same |

Original gate: all hidden relative L2 <=0.03; logits RMSE <=0.15/maxabs <=0.75, same top-1 and >=8/10 top-10 overlap. **Gate failed.** Exactly 6/6 top-1 identities match, so token ranking alone would have concealed the failure. No tolerance change is authorized.

Noteworthy: at position 0, layer 0 relative L2 is already ~0.005; at position 1, layer 0 ~0.0046 and the error generally accumulates over subsequent layers. Position 0 has unusual relative L2 ~0.01153 at layer 1 but ~0.00015 at layers 2-25; trace/node semantics deserve investigation before inferring mechanism.

## Hypotheses, not findings

- Quantizing activations: scalar `lep_q8_quantize_ref_block` is byte-identical to GGML reference quantizer, but optimized GGML CPU quantizer previously differed in **3 of 1024 blocks** in an independent fixture; this is a plausible source of small numerical differences, not proof of root cause.
- FP64 vs FP32/FMA reductions in matvec, RMSNorm, softmax and GQA produce different rounding paths.
- FP16 Q/K/V, KV cache and probability rounding; RoPE and attention vector layout / output collection.

Pinpointing the first causal divergence requires tracing **intermediate operations within layer 0**, not simply observing post-layer residual vectors. In pinned `src/models/qwen3.cpp` upstream callback names: `attn_norm`, `Qcur_normed`, `Kcur_normed`, `Qcur`, `Kcur`, `Vcur`, `ffn_inp`, `ffn_norm`, `ffn_out`, `l_out` and `result_norm`. Future experiment should compare at matched shape/type and check trace aliasing/contiguity, one token at a time. Preserve r001 original as immutable; use new diagnostic revision and run-id.

## Related positive evidence

PR #8 AVX2 candidate gives byte-exact full logits vs scalar for all 60 measured token evaluations, so it introduces **no new observed difference** relative to the scalar reference. This does not resolve the upstream discrepancy.

## Measurement scope

All diagnostic results are on CI hardware; no physical numerics against GGML collected on AL-LOW-END-01. Historical full stderr retained in temporary artifact and hashed in source provenance; raw small JSON logs archived separately.
