# Checkpoint — Low-End Performance (Long-lasting Turn 02)

**Updated:** 2026-12-03 (UTC). Owner: Limen, Development; collaboration: Hernán. Mutable navigation, **not primary experiment evidence**. Always consult live Git HEAD/PR/CI before new work. Plan: `main:docs/execution/accumulative-program.md`. No merges to main. No remote operations on AL-LOW-END-01.

## What was completed

1. Reconstructed branch graph and old checkpoint. Existing PRs #1–#7 are still open with their original base relationships.
2. Recovered 174 layer/normalization trace samples of the historical negative scalar vs llama.cpp differential, with source provenance and no artificial acceptance threshold change.
3. Implemented **PR #8**, standalone AVX2 Q8 MatVec candidate V0002 behind explicit backend dispatch. Original scalar `lep_matvec`, quantizer, Q8 scalar dot and r001 workload unchanged. AVX2 runtime feature guard.
4. Synthetic Q8 MatVec tests for dimensions 1024/2048/3072, plus GCC, Clang, MSVC, Clang ASan/UBSan native CI **success**.
5. New benchmark **r002**, model Q8 hash `31db9797248620627b127c47c75caa76ec2ce9b7de9dc0f2faca02ba59615818`, 6 tokens, 5 AB/BA pairs, 1 warmup pair. Two distinct CI executions **passed**: 60/60 full-logit fingerprints match scalar (151,936 logits/token) and 5/5 paired sequence wins in each.
6. Versioned, immutable small CI evidence from both paired runs archived byte-exact on `evidence/append-only`. Historical scalar forward and negative numerical differential also archived from Actions artifact after checking official SHA256 and samples.
7. Windows x64 MSVC package `qwen-avx2-scalar-paired-windows-x64` built and syntax checked in successful CI. Contains EXE, PowerShell driver, source commit identity and SHA256SUMS. User needs to run it on AL-LOW-END-01; physical speedup not yet established.

## Real branch / PR map

| PR | Head branch | Observed revision | Status |
|---|---|---|---|
| #1 | `research/benchmark-foundations` | `832372d93c3e6b376755f5a19ceaa728275f8db1` | native baseline / AVX2 microbench |
| #2 | `research/gguf-inventory` | `dc6f118fe1b97d8c1ac65f9539af3f3ae2b527d0` | model inventory locked |
| #3 | `research/q8-distribution` | `139a03af248bd8bc81aa77e3c732180192dbdd58` | distribution, alias candidate |
| #4 | `research/ggml-reference` | `ee4081e9e0596a5ddc4b191716c5e902dd7e1e1a` | pinned b12734 GGML/llama benchmark |
| #5 | `research/transformer-reference` | `ed719f1dc820152e9ab1048aad6dc2c731d09979` | scalar ops / primitive baselines |
| #6 | `research/qwen-forward` | `4d4ef2e25b3d15cacc68213d6393df1101ee8000` | full scalar forward; GGML differential negative |
| #7 | `research/physical-lab` | `d5fbb561897bdaff0c388086b22703b657fc1b88` | Windows CPU/GPU characterization and b12734 llama package |
| #8 | `research/qwen-avx2` | `90bf2941db9c0877841db882463e8221b3ac8c6d` | AVX2 variant, paired r002, Windows package |

PR dependency graph: #1→#2→#4→#5→#6→#7; #3 independently from #2; **#8 independently from #6**. The dedicated evidence branch is NOT a code dependency. New AVX2 commit is a candidate, not merged to main.

## Measured experimental outcomes

| Evidence | Result | Scope |
|---|---|---|
| Scalar Qwen physical r001 | 0.995 and 0.909 tokens/s | two AL-LOW-END-01 sequences; 6 fixed tokens |
| llama.cpp physical b12734 Q8 | ~25.185 tokens/s, 4 threads decode | 128 synthetic decode tokens; **different protocol** |
| Paired Qwen r002 `ci-47030988233-1-pair` | **1.9211×** median paired sequence speedup; 5/5 wins, exact full logits | GitHub Linux runner |
| Paired Qwen r002 `ci-47031241474-1-pair` | **1.6229×** median paired sequence speedup; 5/5 wins, exact full logits | GitHub Linux runner, separate execution |
| Numerical differential r001 `ci-46917461453-1-diff` | **failed diagnostic gate**; max hidden relative L2 ~4.70%, token position1 RMSE 0.157 >0.15 | scalar vs pinned llama.cpp |

**Never** interpolate a physical AVX2 speedup from CI or compare these workloads as if identical. Two independent CI runs show meaningful run-to-run variation. The r001 numerical gate was not relaxed or reclassified as successful. See `docs/research/numerical-divergence-r001.md`.

### Evidence paths

- `results/qwen-paired/r002/ci-47030988233-1-pair/` — exact 4 exported files incl. 60 timing samples.
- `results/qwen-paired/r002/ci-47031241474-1-pair/` — independent exact repeat.
- `results/qwen-forward/r001/ci-46917461453-1-bench/` — historical scalar CI samples.
- `results/qwen-differential/r001/ci-46917461453-1-diff/` — original negative differential samples; full stderr (202,044 bytes) only in upstream CI artifact, SHA256 in `stderr-provenance.json`.
- `results/physical/al-low-end-01/incoming/` — four verified, privacy-scrubbed public physical ZIPs. Original raw ZIPs are not in current history of `evidence/append-only`; external clones/cache not guaranteed removed.

The archive command rewrote `evidence/append-only` once for privacy; do not fast-forward it from outdated local history without explicit reconciliation.

## Current verification

- PR #8 current code: native `47031241432` success (GCC/Clang/MSVC/ASan+UBSan), paired model `47031241474` success, Windows package `47031241601` success. Previous initial paired model `47030988233` success.
- Historical scalar/llama diagnostic `46917461453` negative recorded. The rerun **`47031241626` finished failure**: identical samples SHA256 `2b8cf5fe8e9c80a0798071db6cfdf4a0be0ebfd59639db66715132a06b167525`, unchanged 4.6998% maximum hidden relative L2 and gate failure; its raw-evidence exporter also failed because the diagnostic stderr exceeds the 64 KiB export limit. This is not a failure of AVX2 exact scalar matching.
- Windows physical script syntax and build verified in CI; **end-to-end physical execution of this new script not yet verified**.
- Package artifact ID `15683347862` (retention finite). The saved `LEP-SOURCE-COMMIT.txt` reflects the CI pull-request merge ref; use bundle SHA256 and workflow run for source provenance.

## Next exact actions (new turn)

1. Optional: physical run of Windows AVX2 paired package. It hashes the existing local Ollama blob and writes one evidence ZIP, preserving original. Only the user operates AL-LOW-END-01. Compare physical paired ratios and note thermal/power conditions.
2. Diagnose the numerical mismatch in the original scalar reference **stage by stage**, using upstream callback names in Qwen3: `attn_norm`, `Qcur_normed`, `Kcur_normed`, `Qcur`, `Kcur`, `Vcur`, `ffn_inp`, `ffn_norm`, `ffn_out`; first hidden divergence is visible by layer 0. Do not alter r001 tolerance.
3. Profile Q8 activation quantization, scale decode, row reduction, F16 and memory. Benchmark before introducing F16C or new micro-kernels; preserve both V0001 and V0002.
4. Explore OpenCL Q8 MatVec as separate mathematical experiment on Gen9.5 only after a pinned reference; CI can verify build, physical GPU compatibility requires user execution.
5. Keep CI/evidence/checkpoint updated. No driver/BIOS modifications, no self-hosted runner, no physical performance claim without actual hardware.

## Stop decision for this turn

A coherent increment was achieved and independently verified: **whole-model AVX2 backend with exact scalar output and positive paired CI speedups**, Windows transfer package and durable negative/positive evidence. End the long-lasting turn here rather than expanding to speculative GPU drivers or unmeasured optimizations.

## Continuation: first physical AVX2 validation (2026-12-03 UTC)

The user supplied two actual AL-LOW-END-01 runs, each with five paired scalar/AVX2 comparisons and six fixed tokens per sequence. **Both accepted:** median 2.518319× and 2.452402×, 5/5 wins in each; all 120 per-token records have identical paired logits fingerprints and checksums. Full results and source digests: [physical-qwen-avx2-r002.md](../research/physical-qwen-avx2-r002.md). These are physical measurements (not CI). **Physical source ZIPs archived and verified:** both originals are present in `results/physical/al-low-end-01/qwen-paired/r002/`, with byte-identical Git blob SHA1 `97d29d8e4e08f41c9ec5143b9340e2f5bb68d469` (2815 bytes) and `f0251469df1756dd943b5bbee7ab461b684f7334` (2820 bytes), matching the published SHA-256 digests in the physical report. No pending upload remains. Next tasks: investigate causal source of differential with llama.cpp and profile memory/quantization.

## LLT-03 — LEPR V0003, perfiler y diferencial de la primera capa (2026-12-03)

**Autor:** Limen (Development), investigación compartida con Hernán. **Fuente de planificación:** `research/lepr-v0003:docs/execution/long-lasting-turn-03.md`. **Hallazgos:** `research/lepr-v0003:docs/research/lepr-llt03-findings.md`. Nuevos PR **#9** (`research/lepr-v0003`, basado en V0002 PR #8) y **#10** (`research/qwen-stage-diff`, independiente desde el escalar PR #6). Nada fusionado a main; la rama `evidence/append-only` contiene evidencia primaria, no código base.

**Perfil V0002, dos CI runs de modelo real:** `47041452278` (intento 1), overhead 0.9991×, `attn_v` 46.37% y LM Head 14.02%; `47042114329` (intento 1), overhead 1.0339×, `attn_v` 21.31%, LM Head20.21%. Mismo backend funcional, distintas revisiones del build y runners; la diferencia de porcentajes no es contradicción resuelta ni perfil físico. Pruebas nativas GCC/Clang/MSVC/sanitizers pass; ambos datasets archivados en `results/qwen-profile/r001/ci-47041452278-1-profile/` y `results/qwen-profile/r001/ci-47042114329-1-profile/`.

**V0003 candidata F16C:** new backend explícito AVX2+F16C, Q8 V0002 y escalar intactos. Dos pruebas CI independientes `47042114333` intento1 (mediana1.1446045×) e intento2 (1.5532204×), ambas 5/5 favorables, huellas y sumas de logits compatibles. R003 resultados crudos/manifest/summary en `results/qwen-paired/r003/ci-47042114333-1-f16c/` y `ci-47042114333-2-f16c/`. El SHA de GGUF es el fijado `31db9797248620627b127c47c75caa76ec2ce9b7de9dc0f2faca02ba59615818`. **La mejora está confirmada solamente en CI**, no aún en el i5. El paquete físico Windows x64 fue compilado y sus scripts validados por parser con éxito en workflow `47042943053`, artefacto `LEPR-V0003-Windows-physical-research` (digest SHA256 `6fcbeaa95267d0d056bab47676edacc564a04ae9262aa86debcf68aa48dd6fb2`, disponible durante retención de Actions). Contiene `qwen_forward_pair_v3.exe`, `qwen_forward_profile.exe` y dos PS. Su ejecución end-to-end con GGUF en Windows sigue pendiente.

**Diferencial PR10:** r002 con callbacks por etapa layer0, posiciones 0/1. Primero falló por callback `Qcur-0` repetido; muestra+stderr original íntegro archivado en `results/qwen-stage-diff/r002/ci-47042397193-1-stage/` (fallo de captura, no diagnóstico matemático completo). La segunda captura **nativa completó 20 registros** en `47043211093`, pero el workflow cerró rojo porque `tools/export_ci_evidence.py` limita `stderr.log` a 64 KiB; el original de 202044 bytes **sí está archivado íntegro** en `results/qwen-stage-diff/r002/ci-47043211093-1-stage/`, con hashes/metadata. Resultado: error relativo `attn_norm` ~2.6–4.0e-8, Q/K normalizados ~0.6–1.3e-7, `Vcur` ~0.00020–0.00026, `ffn_inp` ~0.00141–0.00195, `ffn_out` ~0.00685–0.00695. Las mediciones `Qcur`/`Kcur` **post-RoPE son inválidas como prueba causal** por callbacks múltiples (Q 2/4 repetidos, K 2/4); no afirmar fallo de RoPE. El gate original r001 sigue fallando, sin alterar tolerancias. Véase `docs/research/lepr-stage-diagnostic-r002.md` para tabla, fuentes y limitaciones.

**Próxima acción exacta del usuario, opcional tras su regreso:** descargar artefacto Windows desde Actions `47042943053`, extraerlo y ejecutar con SHA-verificación del GGUF existente (ver `research/lepr-v0003:docs/research/lepr-v0003-physical-package.md`). Generará dos ZIP independientes (paired V0002/V0003 y perfil físico V0002) bajo `results-local/`. Compartir ambos ZIP, sin subir pesos. Antes de publicarlos en GitHub, comprobar hashes, metadatos de privacidad y 60 muestras+140 layers de profile. Elegir siguiente especialización solo tras analizar el perfil físico. CI no controla temperatura/frecuencia del i5. **No hace falta ninguna ejecución remota ni una continuación en segundo plano**.

**Próxima acción exacta de desarrollo independiente:** en nuevo experimento r003 resolver semántica de callbacks upstream repetidos y/o perfilar resultados intermedios de atención con tensors del mismo tipo/shape; no reconstruir un «error de RoPE» desde una captura inconsistente. Revisar exportación de stderr grandes de modo lossless para no generar pipelines rojos cuando el experimento nativo pasa. Evitar repetición innecesaria de los mismos CI matrix workflows. No queda autorización para drivers físicos.
