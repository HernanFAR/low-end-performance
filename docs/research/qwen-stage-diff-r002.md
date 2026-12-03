# Qwen3-0.6B — diagnóstico interno de primera capa, diferencial r002

**Motivación:** la comparación escalar C contra llama.cpp b12734 en r001 rechazó el gate diagnóstico con máximo hidden relative L2 4.6998%, pero los vectores post-residual por capa no identifican la primera operación causal.

## Contrato fijo antes de instrumentar

- Comparar la capa 0, tokens `[151644,872]` en posiciones 0 y 1, con el mismo GGUF Q8 y misma revisión de llama.cpp `52f6e0247a5a7b0aecaa8e70ac128f6942899c4c`.
- Observar `attn_norm` (1024), `Qcur_normed` (2048), `Kcur_normed` (1024), `Qcur` (2048), `Kcur` (1024), `Vcur` (1024), `ffn_inp` (1024), `ffn_norm` (1024), `ffn_out` (1024) y `l_out` (1024). Los nombres se toman del grafo Qwen3 del upstream fijado. Usar nombres y shape observados para evitar comparar nodos no equivalentes.
- API propia con callback opcional no invasivo: extraer vectores sin cambiar la matemática ni la posición del cache. En upstream `ggml_backend_tensor_get` únicamente para tensores contiguos F32 con la forma esperada.
- Para cada etapa registrar `max_abs`, `RMSE`, `relative_l2`, `cosine`, disponibilidad y conteos. Distinguir primer error no nulo de primer error significativo; no fijar «causa» si sólo existe correlación temporal.
- **No alterar** los criterios de r001. El nuevo r002 es investigación diagnóstica, no reemplazo de gate ni benchmark de tiempo.
- Evidencia `results/qwen-stage-diff/r002/<run-id>/` con `manifest.json`, `samples.jsonl`, `summary.json`, logs o procedencia del log completo si excede el límite de transporte. Registrar tanto éxitos como fallos.
- La ejecución CI utiliza runner ajeno al i5 y no demuestra comportamiento físico de AL-LOW-END-01.

## Criterio de aprendizaje suficiente

Si el primer error aparece ya en `attn_norm`, investigar embeddings y norma. Si aparece en Q/K/V o en operaciones posteriores, comparar exactamente escala/quantización y orden de sumas en ese punto. Ningún cambio de tolerancia o algoritmo sin hipótesis y experimento separados.
