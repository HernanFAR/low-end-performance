# LEPR — programa autónomo de investigación LLT-03

**Responsable:** Limen (Development). **Fecha:** 2026-12-03. **Modo:** turno extendido, con checkpoints y sin límite fijo de iteraciones. La ejecución sucede solamente mientras esté activo este turno; no hay proceso de trabajo en segundo plano después de finalizar la respuesta. **Base:** `research/qwen-avx2`, PR #8. No merge automático.

## 0. Orientación y evidencia previa

La V0001 escalar y V0002 AVX2 generan logits compatibles en el corpus de seis tokens. AL-LOW-END-01 obtuvo 2.518319× y 2.452402× de aceleración mediana pareada en dos corridas físicas, con 10/10 pares favorables, bajo ese protocolo. La comparación escalar vs llama.cpp b12734 falló el criterio diagnóstico r001 (hasta 4.6998% en las activaciones ocultas); **no se considera resuelta**. La velocidad física de llama.cpp (~25.185 tokens/s, 4 threads, decode de 128 tokens) no comparte protocolo con las secuencias cortas de LEPR; **no inferir una brecha causal de 8×**.

Estado documental: `evidence/append-only:docs/execution/checkpoint.md` y `docs/research/physical-qwen-avx2-r002.md`. Ambos ZIP originales están archivados y verificados en `results/physical/al-low-end-01/qwen-paired/r002/`. Preservar la evidencia histórica y las ramas de PR existentes.

## 1. Pregunta de investigación

¿Qué operaciones, representaciones y decisiones de ejecución explican la mayor parte del tiempo de decode en el backend CPU de LEPR, y cuál de esas intervenciones aumenta rendimiento **sin alterar la salida** bajo un experimento pareado comparable?

Éxito de la investigación no equivale a obtener siempre una aceleración. Un resultado negativo bien medido puede cambiar la siguiente decisión.

## 2. Fases y gates

### F0 — Continuidad y contratos

- Inspeccionar realmente refs/PR/CI y fijar revisiones SHA, pesos, toolchain y rama base.
- Corregir las contradicciones documentales observables (estado de ZIP físico), sin falsificar ni reescribir evidencia histórica.
- Crear rama y PR experimentales; ningún cambio a `main` ni `evidence/append-only` salvo evidencia nueva, sin sobrescritura.
- Gate: código fuente y referencia reconstructibles, diferencias respecto a r002 explícitas.

### F1 — Perfil del forward con modelo real

- Diseñar revisión `qwen-profile/r001` y API de instrumentación **opt-in** para evitar contaminar por defecto V0002; mantener API original.
- Medir al menos embedding, normas, proyecciones Q/K/V/O/gate/up/down, RoPE+KV, atención GQA, SwiGLU, LM head, residuales; separar coste de carga/hashing y procesamiento.
- Calibrar overhead con secuencias no instrumentadas en el **mismo runner**, en orden AB/BA. Registrar muestras por token, capa, operación y run, sin mezclar CI con AL-LOW-END-01.
- Gate: APIs correctas y exportables, medidas no negativas/finitas, cobertura de las operaciones, suma de fases consistente con duración total, perfil con y sin instrumentación reproducible. Si overhead >5%, usar evidencia exclusivamente exploratoria y corregir instrumento antes de usarlo como base de decisiones.

### F2 — Clasificar cuellos de botella

- Ejecutar al menos dos perfiles independientes del **modelo real**, fijado por SHA256, con suficientes muestras y sin escoger solamente la mejor.
- Distinguir coste de output head, resto de matrices, cómputo escalar no-matriz, y transferencia/memoria inferida. No afirmar saturación de memoria sin counters.
- Registrar incertidumbre (variabilidad entre corridas, overhead, microarquitectura CI ≠ i5).
- Gate: ranking robusto de operaciones dominantes y un modelo de coste revisable con hipótesis explícitas.

### F3 — V0003 (elegida por evidencia)

- Formular la hipótesis **antes** de editar el kernel; un candidato mínimo por vez, parent V0002 inmutable. Priorización probable: especialización Q8 MatVec/LM head, F16C, cache, reducción acumuladores o multihilo, dependiendo del perfil.
- Benchmark pareado r003 y corrección (logits completos más pruebas sintéticas límite).
- Criterios de aceptación iniciales: igualdad exacta de salidas r002 cuando la intervención preserva semántica; mejora ≥5% en mediana pareada y al menos 4/5 pares favorables en el mismo runner; dos ejecuciones independientes si se declara «mejora confirmada». Negativos/inconclusos se archivan y orientan nuevas hipótesis, no se borran.
- Ningún objetivo numérico prefijado para el i5; la validación física requiere ejecución explícita por Hernán.

### F4 — Divergencia con GGML/llama.cpp

- Revisión `qwen-differential/r002`: trazar primeras operaciones reales de capa 0 en **ambas** implementaciones, matched shapes y formato, incluyendo RMSNorm y Q/K/V. Evitar confundir estadísticas de salida de capas con causa.
- Conservar el gate r001 intacto. Si se encuentra causa, probar corrección independiente de cambios de rendimiento y revalidar ambos backends.
- Los logs GGML pueden superar 64 KiB: corregir el mecanismo de exportación, no truncar evidencia primaria ni declarar CI «verde» ocultando diagnósticos.

### F5 — Exploración adicional rentable

- Sólo después de F1–F3; puede incluir buffer/caché, multihilo, OpenCL minimal, layout de pesos o mejores workloads.
- Toda investigación adicional recibe hipótesis, oracle, benchmark, nueva variante/run id, y evidencia negativa. Evitar cambiar drivers, BIOS, Windows o equipo físico.
- El orden se decide por coste marginal, impacto potencial y capacidad de resolver incertidumbre, no por completar casillas.

## 3. Política de experimentos y recursos

- C17, API C, compilación GCC/Clang/MSVC, sanitizers. Proteger compatibilidad x86 sin AVX2.
- CI pública de bajo coste: no iniciar más pruebas que las necesarias para una hipótesis; evitar workflows redundantes y cancelaciones que pierdan la evidencia. Cachear el GGUF por hash cuando el runner lo permita; nunca subir pesos a Git.
- Mantener run-id exclusivo, `samples.jsonl`, `manifest.json`, `summary.json`, `stderr.log`; comprobar hashes y colisiones. Nada de sustitución destructiva.
- Separar corrección, rendimiento y semántica; «mismo top-1» no demuestra igualdad numérica.
- Si una rama necesita el equipo real, ofrecer paquete Windows reproducible, pero avanzar en tareas independientes sin pretender ejecutar remotamente AL-LOW-END-01.
- No combinar protocoles dispares (6-token real vs 128-token llama-bench) como si fueran mismo benchmark.

## 4. Regla de continuar / regla de cerrar

No cerrar porque se acaba F1, aparece un benchmark positivo o funciona una demo. Tras cada gate examinar: ¿hay una pregunta material con coste bajo que podamos resolver ahora y cambie lo que recomendaremos? Si sí, continuar a otro experimento. Si no, cerrar después de consolidar evidencia.

**Mínimo para un feedback decisivo:** (a) perfil físico o CI del modelo real con overhead evaluado y al menos dos corridas; (b) ranking de cuellos de botella y límites; (c) al menos un candidato optimizador probado **o** una explicación técnicamente falsable de por qué no se puede probar aún; (d) estado del diferencial numérico; (e) siguiente experimento exacto y lo que Hernán tendría que ejecutar, si procede.

Cerrar si: resultados convergen y el próximo cambio depende de hardware, hay CI bloqueada que impide extraer nueva evidencia, los candidatos empiezan a ser hipótesis sin oráculo, o la inversión marginal deja de ser razonable. Ninguna afirmación de proceso asíncrono.

## 5. Transferencia final

Actualizar `evidence/append-only:docs/execution/checkpoint.md` (navegación, no evidencia), enlazar PR, commit SHA, runs y acciones exactas. Elaborar `docs/research/lepr-v0003-findings.md`: **observado** / **inferencia** / **pregunta abierta** / **decisión** / **siguiente acción**. Conservar incluso fallos y regresiones. Indicar explícitamente lo que NO se probó en el i5.
