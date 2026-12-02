# Checkpoint — Low-End Performance

Actualizado: 2026-12-02, turno iniciado aprox. 12:06 Santiago. Este índice mutable no es evidencia primaria. Fuente de verdad de runs: `evidence/append-only:results/`; no sobrescribir archivos de run. Main permanece en planificación; no se han mergeado PRs.

## Reanudación
Leer main:docs/execution/accumulative-program.md y docs/research/qwen3-0.6b.md, y este checkpoint en la rama evidence/append-only. Consultar los heads y CI reales antes de modificar. No repetir referencias ya verificadas. Se consultaron protocolos y operations/BOOTSTRAP-code-development-and-verification.md, ci-cost-policy.md de VSlices; no apareció un procedimiento independiente con nombre exacto autonomous-execution. No C#, ni acciones remotas sobre AL-LOW-END-01.

## Ramas y estado comprobado
| PR | Rama | HEAD observado | CI |
|---|---|---|---|
| [1](https://github.com/HernanFAR/low-end-performance/pull/1) | research/benchmark-foundations | 832372d93c3e6b376755f5a19ceaa728275f8db1 | 46912110913,46913241366 success |
| [2](https://github.com/HernanFAR/low-end-performance/pull/2) | research/gguf-inventory | dc6f118fe1b97d8c1ac65f9539af3f3ae2b527d0 | 46914374468,46914373944 success |
| [3](https://github.com/HernanFAR/low-end-performance/pull/3) | research/q8-distribution | 139a03af248bd8bc81aa77e3c732180192dbdd58 | 46915113884,46915113747 success |
| [4](https://github.com/HernanFAR/low-end-performance/pull/4) | research/ggml-reference | ee4081e9e0596a5ddc4b191716c5e902dd7e1e1a | 46916086070 success; 46916086029 running (dot step passed, llama-bench building) |
| [5](https://github.com/HernanFAR/low-end-performance/pull/5) | research/transformer-reference | 68e9876d1c0ad8f23ef522605a6eca2676a6b291 | 46916445422 queued/in progress |

PR stack: 1→2; 3 and 4 branch independently from 2; 5 from 4. Preserve composability when integrating. No force push or merge to main without distinct decision.

Archive head prior to checkpoint: bec5748c52a912a09811dde1a61cf314b7a43869. 125 files of raw run evidence/excerpt, 1 results README. Prior commits 80ca0a9,12de35e,799ba33,31e4f22,bec5748. Each exported byte verified by git blob SHA before appending; failure runs preserved. CI artifacts retention finite; no durable binaries yet.

## Task status
- A01 verified documentary inventory, no physical execution. A02 source pinned: Ollama v0.40.19 actually references b12734/52f6e0247a5a7b0aecaa8e70ac128f6942899c4c, patch recorded; b12758 independent. Exact Q8 public bytes verified SHA256 31db...5818; FP16 declared not verified yet.
- A03/A04 verified C17 GCC/Clang/MSVC and ASan/UBSan. A05 verified append-only small evidence and collision regression; large binary durability unresolved. A06 verified restricted GGUF v3 reader r002. A07 verified Q8, FP16 pending.
- A08 active direct GGML and full model baseline. A09 active/verified synthetic r001/r002 harness, upstream differential ongoing. A10 ready.
- B01 verified Q8/F16/F32 formats and half conversion. B02 scalar dot and AVX2 exact for full signed int8; scalar quantizer corrected r004 after payload-offset failure; native CI success, direct upstream job in progress.
- B03/B04/B05/B06 active: C scalar operators implemented, not yet verified; test and baseline timings still pending. B07 onward not yet implemented.
- C01 verified limited v0002 vs scalar v0001 in CI: 3.83–4.91x medians, all 81 pairs favorable. Not claimed faster than GGML or physical. C02 onward ready subject to graph.
- D01 verified on actual blob: 311 tensors, 170 Q8, 28 F16,113 F32; 751632384 stored parameters. 722206720 Q8 values, -128 absent, zeros 5537594, zero blocks/scales and nonfinite scales all 0. Entropy 7.67562545 bits/code and 7.86030395 bits/scale; variable width layouts tested by size estimation all expand. embedding/output exact 165306368 bytes each, 0 different. This enables alias candidate, not removal of output compute. D02 ready; D03+ per graph.
- E–I no implementation yet; no physical GPU access. Continue independently where enabled.

## Negative evidence
GGUF r001 (46913794669) failed by requiring general.parameter_count; Ollama synthesizes it, fixed by derived count; r002 passed. Quantizer r001 (46915583090 and 46915582735) failed by writing code at b[i] rather than b[i+2]; fixed with r004 benchmark and GGML r002 run. Preserve both.
## Next exact actions
1. Verify PR4 job 46916086029 completion, archive raw GGML/full model measurements (and failures) plus native rechecks (46916086070). No candidate accepted against upstream until baseline measured.
2. Inspect PR5 native CI 46916445422, fix genuine failures via new revisions, then implement the predeclared primitive timing harness, record results.
3. Compose B07/B08 real-token layer and forward reference, compare logits against llama.cpp C API; use deterministic token IDs and preserve full diagnostic metrics. Benchmark before optimization.
4. D02 investigate exact scale packing or embedding alias; C01 next candidate only after upstream reference archived. E02 Vulkan/Lavapipe in parallel when appropriate.
5. Keep checkpoint updated, preserve all work. No promise of background continuation or duration; workflows already launched may complete after turn.
