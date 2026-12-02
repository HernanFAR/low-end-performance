# GGUF reader r002 — derived parameter count

Supersedes contract r001 for this correction only; preserve its source revision and failed run.

Evidence: CI [46913794669](https://github.com/HernanFAR/low-end-performance/actions/runs/46913794669), exact public Q8 blob SHA-256 verified, reader rejected missing metadata. [Original failure](https://github.com/HernanFAR/low-end-performance/tree/12de35e05bfc38c0e1a01369a06ec87c6d6b733c/results/model-inventory/r001/ci-46913794669-1-q8). Synthetic and native tests passed. This is an error in our metadata assumption, not evidence of a corrupt model.

Source evidence: Ollama v0.40.19 [fs/gguf/model.go](https://github.com/ollama/ollama/blob/8ae8acb81afba9c3c67adf08190964eb7d1207ef/fs/gguf/model.go) assigns `kv.values["general.parameter_count"]` from accumulated metadata.parameterCount. Ollama show output may therefore report a derived value, not a serialized field.

Correction: derive parameter count by safe sum of tensor element counts; require exactly 751632384 in the specified artifact. If general.parameter_count is serialized, require it to agree; absence alone is allowed. Other required metadata remain strict. Report the selected metadata keys, null if absent, and exact reason for failure. Float fields are raw binary32 bit patterns, not decimal floats. Produce structural inventory even when Qwen-specific validation fails, with nonzero exit code; malformed structural input still produces no inventory.

Acceptance: previous malformed fixtures, exact count, missing optional count accepted only with correct derived count, conflicting serialized/derived values rejected. Real Q8 hash and inventory validation repeated in new r002 run. No evidence overwritten.
