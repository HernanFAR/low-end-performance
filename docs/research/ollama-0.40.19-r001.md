# Ollama 0.40.19 — referencia de fuente

Versión cliente/servidor confirmada por diagnóstico local, 2026-12-02. Runner observado: llamacpp CPU para Qwen3.5-2B; no se ha capturado aún el despacho efectivo de Qwen3-0.6B.

- [Ollama tag v0.40.19](https://github.com/ollama/ollama/tree/8ae8acb81afba9c3c67adf08190964eb7d1207ef).
- [LLAMA_CPP_VERSION](https://github.com/ollama/ollama/blob/8ae8acb81afba9c3c67adf08190964eb7d1207ef/LLAMA_CPP_VERSION): b12734.
- [Base llama.cpp](https://github.com/ggml-org/llama.cpp/tree/52f6e0247a5a7b0aecaa8e70ac128f6942899c4c), tag b12734.
- [Parche de compatibilidad](https://github.com/ollama/ollama/blob/8ae8acb81afba9c3c67adf08190964eb7d1207ef/llama/compat/001-llama-cpp-hooks.patch) afecta src/llama-model-loader.cpp y tools/mtmd/mtmd-model.cpp (hooks de traducción/carga de metadatos y tensores). No demuestra que todas las rutas se comporten igual ni que el binario local haya sido compilado exactamente con esos flags.
- b12758 (5a09582d80600fb5b0a8966e870061bddc8a3732) se conserva como referencia independiente posterior. Para el primer diferencial GGML preferir b12734.

La revisión de fuente no sustituye el hash de DLLs instaladas, flags ni profiling. No se ha instalado software en AL-LOW-END-01.
