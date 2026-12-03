# Physical llama.cpp benchmark — r001

- Code: locked upstream llama.cpp **b12734**, commit `52f6e0247a5a7b0aecaa8e70ac128f6942899c4c`, the base used by Ollama v0.40.19; Ollama-specific patches are **not included**.
- Target: Windows x64 MSVC, **CPU-only**, portable AVX2/FMA/F16C codegen; GGML_NATIVE=OFF, GGML_LLAMAFILE=OFF, 1/2/4/8 threads.
- Model: locally supplied Ollama Qwen3-0.6B Q8_0 GGUF, SHA256 `31db9797248620627b127c47c75caa76ec2ce9b7de9dc0f2faca02ba59615818`. Package does not contain weights.
- Protocol: llama-bench `-p 128,512 -n 128 -t 1,2,4,8 -ngl 0 -r 3 -b 512 -ub 128 -ctk f16 -ctv f16 -fa off --repack 1 -o json`. These are synthetic prefill/decode cases. Not direct text generation, and not exactly the six-token scalar-forward protocol.
- CI builds the actual pinned source, checks binary `--version`, packages executable and immutable source identity file. Build provenance established by pinned checkout + workflow artifact; SHA manifest verifies bytes after artifact download, but identity text alone is not an authentication mechanism for arbitrary external binaries.
- Capture `stdout`, `stderr`, exit codes, CPU, OS, power scheme, binary and model hash. All results remain local unless user explicitly shares them.
- Run Windows PowerShell from extracted artifact directory: `powershell -NoProfile -ExecutionPolicy Bypass -File .\llama-physical.ps1 -Model "C:\Users\...\.ollama\models\blobs\sha256-31db..."`.
- Compare under matched thermal/power/background-work conditions. Prior Ollama throughput measurements are not matched.
