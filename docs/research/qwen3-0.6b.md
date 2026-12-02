# Qwen3-0.6B — Anatomía computacional y oportunidades de optimización

**Revisión:** 01 · 2026-12-02  
**Autoría de la investigación documental:** Limen, en colaboración con Hernán.  
**Estado:** reconstrucción técnica inicial; hipótesis pendientes de reproducción.  
**Plataforma objetivo:** AL-LOW-END-01 (CPU AVX2, sin GPU dedicada).

## 0. Propósito y delimitación

Investigar cómo ejecutar Qwen3-0.6B de forma más eficiente en hardware de consumo limitado, aprovechando tanto su matemática como las regularidades observables de sus propias representaciones internas. La intención no es desarrollar inmediatamente otro runtime general ni reducir indiscriminadamente la precisión. El caso prioritario es el mismo checkpoint Q8_0 que se utiliza mediante Ollama; FP16 es la segunda referencia. El modelo original de Hugging Face se publica en BF16: no confundir ese formato con el FP16 de Ollama.

Este documento distingue:
- **D**: hecho documental comprobado en las fuentes.
- **C**: cálculo derivado de dimensiones/documentos.
- **O**: observación histórica local, no benchmark controlado.
- **H**: hipótesis o propuesta de experimento; no resultado.

Una optimización puede preservar exactamente los bytes y las operaciones de referencia, preservar la función matemática con diferencias de redondeo, preservar la distribución de sampling bajo condiciones específicas, o alterar aproximadamente el comportamiento. Estas garantías no son intercambiables. La última categoría requiere evidencia semántica y debe mantenerse separada de la ejecución de referencia.

## 1. Identidad del modelo

Fuentes primarias [S1–S5]. Es un transformer causal denso (no MoE) de 28 capas, con atención agrupada y MLP SwiGLU. El informe técnico describe modos thinking y non-thinking dentro de un mismo checkpoint; cambiar el modo modifica el trabajo solicitado, no la arquitectura. No confundir Qwen3-0.6B con Qwen3-0.6B-Base, Qwen3-Embedding ni Qwen3.5.

| Propiedad (D) | Valor |
|---|---:|
| Dimensión residual H | 1024 |
| Capas L | 28 |
| Cabezas Q | 16 |
| Cabezas K/V | 8 |
| Dimensión de cabeza D | 128 |
| Dimensión Q | 2048 |
| Dimensión K y V | 1024 |
| Dimensión MLP F | 3072 |
| Vocabulario V | 151936 |
| Epsilon RMSNorm | 1e-6 |
| Base RoPE | 1000000 |
| Bias de proyecciones de atención | No |
| Ventana deslizante | No |
| Pesos embedding/head en configuración original | Compartidos |
| Contexto anunciado en model card | 32768 |
| max_position_embeddings / metadata GGUF observada | 40960 |

La dimensión Q no es H: cada cabeza tiene 128 elementos, por lo que 16 × 128 = 2048. El contexto anunciado, el límite de configuración y el contexto realmente asignado por Ollama son tres conceptos distintos. El contexto efectivo debe registrarse en cada medición.

### 1.1 Artefacto de ejecución

Ollama: `qwen3:0.6b-q8_0`, blob público identificado por prefijo `31db97972486` (832 MB publicados). El inventario remoto permite observar tensores y formatos, pero no prueba que un blob local sea idéntico ni que dos matrices sean iguales. Fijar SHA-256 completo del GGUF, plantilla, tokenizer, parámetros y versión de Ollama antes del primer benchmark reproducible. El inventario de las 28 capas debe exportarse y verificarse por programa.

| Tensor GGUF | Forma GGUF (entrada, salida) | Tipo observado |
|---|---|---|
| token_embd.weight | 1024 × 151936 | Q8_0 |
| blk.i.attn_q.weight | 1024 × 2048 | Q8_0 |
| blk.i.attn_k.weight | 1024 × 1024 | Q8_0 |
| blk.i.attn_v.weight | 1024 × 1024 | F16 |
| blk.i.attn_output.weight | 2048 × 1024 | Q8_0 |
| blk.i.ffn_gate.weight | 1024 × 3072 | Q8_0 |
| blk.i.ffn_up.weight | 1024 × 3072 | Q8_0 |
| blk.i.ffn_down.weight | 3072 × 1024 | Q8_0 |
| blk.i.attn_norm.weight / ffn_norm.weight | 1024 | F32 |
| blk.i.attn_q_norm.weight / attn_k_norm.weight | 128 | F32 |
| output_norm.weight | 1024 | F32 |
| output.weight | 1024 × 151936 | Q8_0 |

La forma GGUF se expresa aquí con el eje de entrada primero; en notación matemática de matrices columna se utiliza (salida, entrada). No asumir que todas las matrices de un GGUF etiquetado Q8_0 sean Q8_0. En particular V usa F16. El fichero observado tiene embedding y head separados; el modelo original declara pesos ligados. Antes de deduplicar, verificar igualdad byte a byte o equivalencia de la representación y condiciones de uso. No asumir igualdad por la configuración original.

## 2. Matemática de una inferencia

Sea h un vector columna de H elementos y t una posición absoluta. La entrada es la fila de embedding correspondiente al token. En el prefill se calculan varias posiciones en paralelo con máscara causal; durante decode se calcula una posición nueva por paso utilizando el estado previo (KV cache).

### 2.1 Normalización

RMSNorm(x; gamma) = gamma ⊙ x / sqrt(sum(x_i²)/n + epsilon).

La escala es aprendida y depende de la dimensión; no hay sustracción de media. Hay RMSNorm residual antes de atención y MLP, normalizaciones independientes de Q y K por cabeza, y una normalización residual final. Las dos primeras y la última actúan sobre 1024 elementos; las de cabeza sobre 128. V no recibe QK-Norm.

### 2.2 Atención agrupada

En la capa l:

```text
u = RMSNorm(h, gamma_attn)
q = reshape(Wq u, 16, 128)
k = reshape(Wk u, 8, 128)
v = reshape(Wv u, 8, 128)
q_j = RoPE(RMSNorm(q_j, gamma_q), t)
k_g = RoPE(RMSNorm(k_g, gamma_k), t)
cache[l,t] = (k, v)
```

RoPE aplica rotaciones 2D a pares de componentes. Para D=128, la frecuencia del par i es theta^(-2i/D); el ángulo es t veces esa frecuencia. Si el layout usa mitades, emparejar componentes i e i+64, no asumir pares adyacentes sin inspeccionar la conversión a GGUF y el modo RoPE del backend. El resultado matemático debe conservar la convención de la implementación de referencia.

Cada cabeza Q j comparte K/V con g=floor(j/2). Para s <= t:

```text
score[j,s] = dot(q_j, k[g,s]) / sqrt(128)
p[j,:] = softmax(score[j,:] + causal_mask)
a_j = sum_s p[j,s] * v[g,s]
r = h + Wo concat(a_0, ..., a_15)
```

Softmax estable: restar el máximo antes de exponenciar. El factor 1/sqrt(128) pertenece a la matemática; puede integrarse en una operación si se verifica el error numérico. En decode no se recalculan K/V pasados. El uso de dos cabezas Q por cada K/V permite reutilizar lecturas, no omitir una de las dos consultas.

### 2.3 MLP SwiGLU

```text
z = RMSNorm(r, gamma_ffn)
g = Wgate z
u = Wup z
a = SiLU(g) ⊙ u
h_next = r + Wdown a
SiLU(x) = x / (1 + exp(-x))
```

Gate y Up leen la misma entrada; Down consume un vector de 3072 elementos. Cada columna j de Wdown aporta a_j * Wdown[:,j] al residual. Esta descomposición será una de las principales superficies de medición interna: permite distinguir activación pequeña de contribución realmente pequeña.

### 2.4 Salida y generación

Después de la capa 28, normalizar h y proyectar a 151936 logits mediante Wout. El sampler transforma esos logits según configuración (por ejemplo temperatura, top-k/top-p, penalizaciones o gramática). El token elegido vuelve a alimentar el modelo en el próximo paso. Tokenización, plantilla thinking/non-thinking, tokens de parada, gramática y sampling son parte del contrato de inferencia. Para comparación numérica usar teacher forcing sobre los mismos IDs; para comportamiento libre registrar además configuración del sampler y semillas.

## 3. Presupuesto de computación y memoria (C)

| Matriz de una capa | Pesos | MAC/token |
|---|---:|---:|
| Wq | 2097152 | 2097152 |
| Wk | 1048576 | 1048576 |
| Wv | 1048576 | 1048576 |
| Wo | 2097152 | 2097152 |
| Wgate | 3145728 | 3145728 |
| Wup | 3145728 | 3145728 |
| Wdown | 3145728 | 3145728 |
| Total capa | 15728640 | 15728640 |

Las 28 capas contienen 440401920 pesos matriciales; el head aporta 155582464. Total matricial por decode: 595984384 MAC/token, sin atención temporal, normalizaciones, activaciones, cuantización ni sampling. El modelo ligado incluye además 65536 parámetros de normalización, total 596049920. El almacenamiento duplicado de embedding/head puede llevar a 751632384 entradas contadas, no a una red funcionalmente más grande en la misma proporción. Leer la fila del embedding no implica recorrer toda esa matriz.

Q8_0 ocupa 34 bytes por 32 pesos (1.0625 bytes/peso). Con el inventario observado y V en FP16:

| Grupo | Bytes de matrices por paso de decode |
|---|---:|
| MLP | 280756224 |
| Proyecciones de atención | 214695936 |
| LM head | 165306368 |
| Total | 660758528 (~660.76 MB decimales) |

FP16 ideal para esas matrices: 1191968768 bytes (~1191.97 MB). No incluye lectura de caché KV, buffers, escalas F32, otras operaciones o copias. No equivale a RSS, tamaño del archivo ni tráfico DRAM medido; es un volumen lógico. Una implementación puede releer, cachear o reutilizar partes.

Para contexto de longitud T, atención QK + PV requiere aproximadamente 114688*T MAC por paso de decode en todo el modelo. Para cache K y V en FP16, almacenamiento lógico = 28*2*8*128*2*T = 114688*T bytes. A 2048 tokens: 224 MiB; a 4096: 448 MiB; a 32768: 3.5 GiB, sin alineación ni metadatos. Este tamaño no supone que el backend lea necesariamente toda la caché de esa manera. Con contexto largo el problema deja de estar limitado únicamente por las matrices.

### 3.1 Baseline histórico (O)

Se inspeccionaron los registros de dos archivos experimentales privados; se publican únicamente agregados técnicos, no entradas, prompts ni resultados individuales.

| Fuente | Q8_0 | FP16 |
|---|---:|---:|
| direct-v1: llamadas del modelo | 290 | 290 |
| direct-v1: mediana de eval_count/(eval_duration/1e9) | 28.4089 t/s | 15.0568 t/s |
| direct-v1: velocidad ponderada por tiempo | 26.6312 t/s | 12.9818 t/s |
| direct-v1: rango | 18.7969–31.0525 | 3.7931–19.2034 |
| direct-v1: contratos válidos | 290/290 | 290/290 |
| experiment-004: clasificación correcta | 36/48 | 36/48 |
| experiment-004: tokens de salida | 525 | 525 |
| experiment-004: duración total acumulada | 46.229 s | 53.593 s |

Las 48 clases predichas coinciden por par (Task, Attempt), no sólo los totales. Eso no demuestra igualdad de logits, respuestas completas ni equivalencia en otros dominios. Las 48 llamadas contienen 16 tareas repetidas, por lo que no deben tratarse como 48 observaciones independientes para inferencia estadística.

Identificadores de procedencia:
- direct-v1.zip, SHA-256 d32407434696d40325e7d36ac64cc3c10eb05bb05bc9ffd028b2b4755dddb674, 1740 registros totales en results.jsonl.
- experiment-004-Both-20261129-202918.zip, SHA-256 591bd03ba302c0cf7cc875968f362bb7e1c217478729609db905aac5d1017fe9, 288 registros totales; results.jsonl y summary.json.

El sistema realizaba trabajo concurrente durante algunas pruebas; no se controlaron temperatura, versiones, ancho de banda, contexto ni energía de forma exhaustiva. No se localizaron los ZIP denominados Results v1 / Results Continuation de la petición original. No confundir esta evidencia con mediciones nuevas.

Flujo lógico equivalente: 0.660758528 GB × 28.4089 t/s = 18.77 GB/s en Q8; 1.191968768 GB × 15.0568 t/s = 17.95 GB/s en FP16. La proximidad apoya una hipótesis de presión de memoria, no prueba saturación. El techo nominal de ancho de banda del i5 no es el ancho de banda sostenido medido. Medir STREAM, lectura de bloques con patrón real, contadores y tiempos por operador.

## 4. Realización Q8_0 y mapa de upstream

La representación GGML de referencia usa bloques de 32 int8 y una escala half. Para activaciones cuantizadas: d=max(abs(x))/127 y q=round(x/d); tratamiento explícito del caso nulo. La escala almacenada se redondea a FP16; la referencia calcula q con la escala antes de ese redondeo. La variante SIMD puede emplear otra convención de redondeo en empates: la prueba debe especificar cuál se reproduce. Un producto de bloques se calcula como d_w*d_x*sum(q_w*q_x). Cuantizar activaciones no es igual a calcular un dot exacto con activaciones FP32; preservar el camino efectivo de GGML es el objetivo inicial.

En AVX2 sin VNNI existe una descomposición con magnitud unsigned, signo del otro operando, multiplicación y suma adyacente int16, y reducción int32. Para valores en [-127,127], 2*127²=32258 < 32767: no hay saturación de las parejas. No extender esa prueba automáticamente a -128: puede fallar tanto por negación como por saturación. Validar bytes reales y probar extremos, todos los signos, cero, escala subnormal y empates; usar ruta segura widening si el dominio no está garantizado.

| Superficie upstream | Qué reconstruir antes de competir |
|---|---|
| llama.cpp/src/models/qwen3.cpp | Grafo, shapes, puntos de captura, Q/K norm, RoPE, FFN, logits. |
| ggml/src/ggml-common.h | Layout de block_q8_0 y tipos escalares. |
| ggml/src/ggml-quants.c | Cuantización/descuantización de referencia. |
| ggml/src/ggml-cpu/quants.c y arch/x86/quants.c | Dot, ruta AVX2/FMA, dispatch. |
| ggml/src/ggml-cpu/ | GEMV/GEMM, repacking, threading, buffers y backends especializados. |
| llama.cpp/tools/llama-bench | Prefill/decode separados; condiciones de ejecución. |
| ollama/ollama | Versión efectiva de llama.cpp/GGML, parches, selección de runner y opciones. |

La revisión de Transformers se fija en v4.51.3; la inspección de llama.cpp fue sobre master y todavía no se ha fijado su SHA ni el de Ollama instalado. No se ha confirmado que el kernel genérico de dot sea la ruta efectiva de cada matriz. Antes de afirmar una mejora, registrar símbolos ejecutados, flags, layout y comparación con el mejor camino upstream disponible. Conservar licencias y atribución al portar código; preferir especificación matemática y pruebas independientes. No copiar implementaciones de otros proyectos sin respetar su licencia.

## 5. Oportunidades que conservan la matemática (H)

| ID | Hipótesis | Métrica que la orienta | Riesgo o comparación |
|---|---|---|---|
| E01 | Especializar 1024/2048/3072, AVX2/FMA, varios acumuladores y prefetch | Ciclos/fila, instrucciones, stalls | Comparar con dispatch/repacking upstream real; sin beneficio garantizado. |
| E02 | Reempacar Q8 por grupos de filas; separar escalas y bytes | Bytes físicos, caché, ciclos/elemento | El padding puede aumentar el tráfico; evaluar conversión, RSS y amortización. |
| E03 | Reusar activación cuantizada para Q/K y Gate/Up | Conversiones/token, bytes temporales | V es F16; no imponer Q8 en esa ruta. Confirmar reuso actual de GGML. |
| E04 | Fusionar gate/up, SiLU y producto; planificar buffers estáticos | Tiempo por subgrafo, asignaciones | Evitar materialización sin cambiar resultados más allá de tolerancia. |
| E05 | GQA conjunta por par Q, softmax online y tiling KV | Lecturas de cache, tiempo según T | FlashAttention [S8] orienta el diseño IO-aware; no extrapolar sus resultados GPU. |
| E06 | Saltar bloques de pesos o activaciones exactamente cero | Fracción de bloques cero, accesibilidad del layout | Solo si el resultado sigue siendo exacto y el ahorro supera branching/índices. |
| E07 | LM head por tiles; cálculo exacto de candidatos permitidos en gramática | Tamaño conjunto legal, lecturas head, tiempo tokenizer | Evaluar pipeline completo de penalizaciones, top-k/top-p y máscara; solo exacto si se preserva distribución. |
| E08 | Reuso entre tokens: prefill por lotes y decodificación especulativa verificada | Tasa aceptación, tokens aceptados/paso, coste draft | Algoritmo de verificación debe preservar target [S9]; en 0.6B el overhead puede dominar. |
| E09 | Planificación CPU/iGPU y memoria compartida | Ancho de banda concurrente, copias, sincronización y potencia | CPU e iGPU comparten RAM y presupuesto térmico. |
| E10 | Deduplicación física embedding/head cuando sea demostrable | Igualdad de pesos, RSS | No reduce automáticamente bytes por token del head; conservar diferencias si las hay. |

La transformación por permutación común de filas de Wgate y Wup y columnas de Wdown es algebraicamente equivalente: puede acercar neuronas con similar patrón de acceso. En Q8_0 no reordenar columnas dentro de bloques ingenuamente: mover un elemento a otro bloque cambia su escala; preservar representación por bloques o comprobar exactamente la descuantización. Es una oportunidad de layout, no permiso para recuantizar.

## 6. Optimización orientada por las métricas internas del propio modelo (H)

La cuestión central: ¿cuánto de la computación ejecutada contribuye realmente a resolver un token o una tarea? No se presupone redundancia, ni que una capa poco activa sea poco importante. Instrumentar primero, intervenir después.

### 6.1 SwiGLU: contribución, sparsity y localidad

Para cada capa, token y neurona j capturar gate g_j, up u_j y producto a_j. Calcular cuantiles de |a_j|, fracción de ceros exactos, masa L1/L2 retenida por top-k, frecuencia de activación, persistencia temporal y concentración por bloques de 32/64/128. Adicionalmente calcular c_j = |a_j| * ||Wdown[:,j]||_2.

Para un conjunto S de neuronas omitidas, la perturbación inmediata del MLP es Δ = sum_{j∈S} a_j Wdown[:,j]. Por desigualdad triangular, ||Δ||₂ <= sum_{j∈S} c_j. Es una cota local conservadora, no una garantía sobre los logits finales. Comparar la norma real de Δ y su amplificación por capas posteriores. Los errores pueden cancelarse o amplificarse.

Medir también energía capturada por bloques contiguos y la estabilidad del conjunto activo entre tokens, prompts y dominios. La dispersión por elemento no produce necesariamente speedup: Wdown está organizado por filas y los accesos dispersos a columnas pueden destruir localidad. Omisión posterior a Gate/Up ahorra como máximo parte de Down, no las tres proyecciones. Para omitir Gate/Up hace falta un predictor barato y validar falsos negativos y recuperación. Una SiLU pequeña por sí sola no basta si Up es grande.

- CATS [S10]: umbral contextual de activación para introducir sparsity. Inspiración, no evidencia de que Qwen3-0.6B tolere el mismo porcentaje.
- PowerInfer [S11]: estudia regularidades de activación y colocación de neuronas calientes/frías. Aplicar a CPU/iGPU compartida sólo tras medir persistencia y coste de acceso.
- Deja Vu [S12]: predicción de sparsity contextual en atención y MLP. Separar coste predictivo de ahorro real; no asumir su efectividad en este modelo.

Experimento S01: perfilar sin intervenir; S02: umbral por capa con intervención teacher-forced; S03: traducir sólo la sparsity observada a un kernel realmente más rápido y evaluar generación libre. Registrar resultados negativos. No entrenar ni calibrar con el conjunto reservado de evaluación.

### 6.2 Profundidad y estabilidad del residual

Capturar h_l, residual antes/después de atención y FFN. Medir ||Δh_l||₂/(||h_l||₂+eps), coseno(h_l,h_{l+1}), cambios de norma, divergencia de logits al proyectar estados intermedios con normalización final (logit lens), estabilidad top-k y margen del token elegido. Logit lens no garantiza que una representación intermedia esté alineada semánticamente con el head final.

Intervención: omitir una rama o capa a la vez y medir error propagado, no sólo similitud del residual. Probar predictores de salida temprana y verificación posterior. Atención: saltar capas en decode puede dejar entradas K/V inexistentes o incoherentes para tokens futuros; un protocolo debe reconstruir o mantener el estado necesario. LayerSkip [S13] emplea entrenamiento específico y verificación; no asumir que Qwen stock admite salida temprana de calidad. Entropía baja o un margen grande no prueban corrección.

### 6.3 Atención y memoria temporal

Medir por capa, cabeza y token: entropía normalizada de p, masa top-k, distancia relativa de atención, masa en posiciones antiguas y similitud entre las dos consultas de cada grupo KV. Registrar distribución y outliers de K/V por canal y token, rango y sensibilidad a cuantización. Evitar guardar matrices de atención completas para contextos enormes: calcular agregados online y capturar muestras.

Hipótesis: bloques de cache con poca contribución recurrente, compactación o precisión adaptativa. Una masa baja en un paso no demuestra irrelevancia futura; el descarte de contexto y la cuantización KV alteran el modelo. KIVI [S14] orienta la investigación de distribuciones K/V distintas; comenzar con cache FP16 de referencia, evaluar Q8 u otra precisión sólo separadamente. Pruebas de recuperación de información distante y dependencias cruzadas son imprescindibles.

### 6.4 Pesos, escalas y correlaciones

Medir histogramas de int8, escalas de bloques, entropía, fracción de pesos cero, correlación entre filas/columnas, rango efectivo y sensibilidad mediante ablaciones. Una matriz de bajo rango aproximado puede reducir lecturas, pero cambia la función; una compresión sin pérdida puede ahorrar bytes físicos si su coste de decodificación es menor. La similitud de pesos no permite deduplicar por sí sola. Para cuantización adaptativa evaluar sensibilidad por tensor y conservar especial atención a V, que el artefacto distribuye en F16. No es prioridad bajar de Q8.

### 6.5 Logits y presupuesto de resolución

Medir entropía, margen top1/top2, estabilidad de candidatos en posiciones vecinas, tokens de thinking y tiempo hasta respuesta correcta. En tareas con contrato JSON, la gramática puede reducir el conjunto de tokens legales. Examinar si la máscara puede adelantarse al cálculo de logits bajo el contrato exacto del sampler. Diferenciar optimizar una distribución condicionada de cambiar la tarea. Un menor presupuesto de pensamiento puede mejorar tiempo total sin acelerar cada paso; medir calidad y longitud, no mezclarlo con mejoras del kernel.

## 7. Instrumentación mínima y contrato experimental

Registrar un run-id, SHA del checkpoint/GGUF, código, compilador y runtime, CPU/ISA, RAM y canales, SO, threads, afinidad, límites de potencia, contexto, batch/ubatch, cache type, prompt token IDs (privados cuando corresponda), output token IDs, sampler y semillas. Capturar prefill y decode por separado y TTFT, latencia por token y percentiles. Medir throughput, RSS/working set, tráfico físico cuando haya contadores, tiempo y energía si hay instrumentación fiable.

Puntos de captura: embedding, RMSNorm, Q/K antes y después de RoPE, V, scores/softmax agregados, atención proyectada, residual, gate/up/producto, down, residual final, logits. En teacher forcing usar posiciones y tokens idénticos, sincronizar cache y distinguir valores previos/posteriores a cuantización. Guardar métricas agregadas por capa y token; capturas completas sólo para un conjunto diagnóstico pequeño. Instrumentación debe poder desactivarse por completo para benchmark.

Pruebas:
1. Referencia escalar con fixtures pequeños y extremos; distinguir tolerancia de bitwise.
2. Diferencial contra kernels GGML reales con bytes idénticos y distintas alineaciones.
3. Diferencial por capa y logits: max absoluto, RMSE, coseno, KL/JS sobre probabilidades cuando corresponda, top-k overlap, token top1. Definir tolerancias y precisión del oracle antes de comparar.
4. Generación libre con controles de seed/sampler; registro de divergencias y tareas semánticas pareadas. Usar exactitud, cumplimiento de contrato, errores por clase, omisiones y afirmaciones no soportadas; separar tareas repetidas al calcular intervalos. Incorporar dominios no usados para calibración y contextos largos.
5. Rendimiento: varias repeticiones, warmup, orden aleatorizado/intercalado, medidas frías y calientes por separado, distribución (no sólo mejor resultado), carga de fondo y temperaturas. Un speedup debe superar variación y overhead; fijar umbrales de no inferioridad por experimento antes de evaluar.
6. Publicar datos no sensibles, configuración, scripts y resultados negativos; no publicar prompts privados sin autorización.

## 8. Compilación y realización comunitaria

Interfaz experimental C# (.NET 10, intrinsics, memoria alineada, punteros bajo fronteras verificadas). Comparar Release JIT con PGO, NativeAOT orientado a velocidad y variantes de ISA, C con GCC/Clang/MSVC y, si existe evidencia de margen, ensamblador manual AVX2. No presumir AOT superior al JIT. C ABI permite consumir kernels en ambos sentidos (LibraryImport y exportaciones NativeAOT); medir overhead por bloque o matriz y preservar ABI, rangos y convenciones de llamada. Capturar código máquina (JIT/objdump), usar LLVM-MCA como modelo estático, no como sustituto de medición.

GitHub Actions en repositorio público: compilación, tests diferenciales y smoke benchmarks en Linux/Windows x64; runners arm64 sólo como portabilidad futura. Verificar AVX2 antes de ejecutar y registrar skip explícito. Usar runners estándar y no iniciar runners de pago sin decisión. Rendimiento CI es evidencia de ese runner, no de AL-LOW-END-01. Benchmark físico sobre i5-8265U, 16 GB RAM e iGPU UHD 620; verificar inventario, canales de memoria y condiciones reales. Priorizar pesos residentes en RAM; SSD SATA no es sustituto eficiente de DRAM.

## 9. Secuencia de investigación

| Paso | Entregable / criterio de salida |
|---|---|
| R01 | Fijar revisiones y blob; inventario local por tensor; reproducir Ollama/llama.cpp. |
| R02 | Baseline por fase y operador, ancho de banda real, capturas de activaciones en prompts de calibración. |
| R03 | Kernel Q8 escalar y upstream C compilado; diferencial sobre formatos y dimensiones reales. |
| R04 | C# AVX2/JIT/NativeAOT, C y eventualmente ASM; equivalencia y disassembly. |
| R05 | MatVec, repacking, reutilización y fusión; probar primero E01–E05. |
| R06 | Atlas de métricas internas por capa/token; probar S01 sin intervención. |
| R07 | Ablaciones aisladas y sparsity estructurada; pruebas semánticas reservadas. |
| R08 | Integración, comparación de motor completo y ejecución física. |

Primera prioridad: conocer y medir la realización existente y determinar si el cuello es memoria, cálculo o coordinación. En paralelo diseñar captura de métricas del MLP y de atención, con especial interés en c_j y granularidad por bloques. No se exige implementar un motor completo para publicar una mejora pequeña y reproducible.

No hay kernels nuevos, capturas de activación, CI ni aceleraciones medidas en esta revisión. Los otros modelos Qwen3.5-0.8B y Qwen3.5-2B quedan fuera hasta reconstruir sus propias arquitecturas.

## Fuentes y antecedentes

- [S1] Qwen, [configuración fijada de Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/blob/167b8104f88905a951069f5f95f9776908da5f68/config.json).
- [S2] Qwen, [model card](https://huggingface.co/Qwen/Qwen3-0.6B).
- [S3] Yang et al., [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388), 2025.
- [S4] Hugging Face, [Qwen3 en Transformers v4.51.3](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py).
- [S5] Ollama, [inventario GGUF del blob Q8_0](https://ollama.com/library/qwen3:0.6b-q8_0/blobs/31db97972486).
- [S6] ggml-org, [grafo Qwen3](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen3.cpp), [layout](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h), [cuantización](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c), [kernels x86](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/x86/quants.c). Ramas móviles: pendiente fijar commit.
- [S7] [Ollama upstream](https://github.com/ollama/ollama); revisión exacta instalada pendiente.
- [S8] Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135), 2022.
- [S9] Leviathan et al., [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html), 2023.
- [S10] Lee et al., [CATS](https://arxiv.org/abs/2404.08763), 2024.
- [S11] Song et al., [PowerInfer](https://arxiv.org/abs/2312.12456), 2023–2024.
- [S12] Liu et al., [Deja Vu](https://arxiv.org/abs/2310.17157), 2023.
- [S13] Elhoushi et al., [LayerSkip](https://aclanthology.org/2024.acl-long.681/), 2024.
- [S14] Liu et al., [KIVI](https://proceedings.mlr.press/v235/liu24bz.html), 2024.

Fuentes consultadas el 2026-12-02. Los papers son antecedentes de estrategias, no validaciones de su transferencia a este checkpoint o hardware.
