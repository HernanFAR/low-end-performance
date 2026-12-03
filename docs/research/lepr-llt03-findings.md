# LEPR — LLT-03: hallazgos y decisiones

**Fecha:** 2026-12-03. **Responsable:** Limen, Development. **Estado:** realización experimental V0003 terminada en CI, pendiente validación física; investigación numérica diferencial en PR #10.

## 1. Realizado y observado

### A. Base física inalterada

- V0001 escalar vs V0002 AVX2: dos runs en i5-8265U AL-LOW-END-01, mediana 2.518319× y 2.452402×; 10/10 pares favorables, perfiles SHA verificables en `evidence/append-only:results/physical/al-low-end-01/qwen-paired/r002/`.
- No se han ejecutado V0003 ni el nuevo profiler en ese computador. No extrapolar throughput a un protocolo diferente.

### B. Perfil por operaciones con Qwen real

- API opt-in de 19 fases, layer granularity, con control no instrumentado. 60 muestras de tiempo y 140 vectores de tiempos por capas por run; modelo SHA256 fijado. La ruta V0002 no altera sus cálculos.
- CI run `47041452278` intento 1: overhead mediano `0.9991239×`, etapa `attn_v` 46.37% del wall, LM Head 14.02%, FFN Gate/Up/Down 24.34%, accounted fraction 99.9836%. Evidencia `results/qwen-profile/r001/ci-47041452278-1-profile/`.
- CI run `47042114329` intento 1: overhead `1.0339139×`, `attn_v`21.31%, LM Head20.21%, FFN Gate/Up/Down36.82%, accounted fraction 99.9885%. Evidencia `results/qwen-profile/r001/ci-47042114329-1-profile/`. La segunda medición usa otra revisión del código (backend nuevo enlazado) y un runner diferente; compara el backend V0002 pero **no constituye repetición controlada de un binario idéntico**.
- Ambos pasaron la compuerta predeclarada de overhead ≤1.05 y preservaron las huellas/sumas de logits.
- **Inferencia:** el coste del F16 escalar puede dominar ciertas condiciones; el ranking exacto **no es transportable sin nueva medición** al i5. Las fases medidas son intervalos de reloj, no contadores DRAM ni perfil hardware.

### C. V0003 especializada en F16C

- Hipótesis y gate predeclarados en `docs/research/qwen-f16c-v0003-hypothesis.md`, antes de implementar. Se añadió `LEP_QWEN_AVX2_F16C` con check ISA+OS, convirtiendo y multiplicando F16 en lotes de 8 y conservando el orden de sumas FP64. AVX2 Q8 original y escalar permanecen disponibles.
- C17, GCC/Clang/MSVC, pruebas sintéticas F16 normales/subnormales, valores no finitos, y sanitizers: **pass** en acciones nativas r003.
- CI `47042114333`, intento 1: **1.1446045×** mediana V0002/V0003, 5/5 favorable, logits completos coincidentes. `results/qwen-paired/r003/ci-47042114333-1-f16c/`.
- CI `47042114333`, intento 2: **1.5532204×** mediana, 5/5 favorable, logits completos coincidentes. `results/qwen-paired/r003/ci-47042114333-2-f16c/`.
- **Resultado:** V0003 supera el gate de mejora ≥5% en dos intentos independientes de CI; aceleración numérica de esos runners, no de AL-LOW-END-01. La amplitud entre 1.145× y1.553× exige cautela al atribuir magnitud específica.
- Los resultados negativos de infraestructura también se conservan en el historial CI: primera versión de `run_forward_pair_v3.py` tenía error de sintaxis, corregido antes de ambas mediciones aprobadas.

### D. Entrega Windows

- `47042943053`: MSVC/PowerShell parser y generación de paquete **success**. Nombre artefacto `LEPR-V0003-Windows-physical-research`; incluye `qwen_forward_pair_v3.exe`, `qwen_forward_profile.exe`, ambos PS, SHA256SUMS, revisión origen, README.
- `docs/research/lepr-v0003-physical-package.md` contiene exactamente las instrucciones. Las dos pruebas deben producir ZIP distintos en `results-local/qwen-paired/r003/` y `results-local/qwen-profile/r001/`.
- **Pendiente:** ejecutar los PS con el GGUF que existe localmente en el i5; no se enviaron comandos remotos, no se modificaron drivers o BIOS ni se habilitó runner público en el PC.
- La primera versión de paquete Windows falló por sintaxis PowerShell en el profiler; se corrigió y verificó por parser y build. No se ha validado end-to-end el script físico con GGUF en Windows.

## 2. Qué NO quedó demostrado

- No se ha identificado aún la primera operación causal de la divergencia numérica con llama.cpp b12734. El gate r001 sigue fallando (máximo hidden relative L2 ~4.7%, logits RMSE0.157 en posición1 >0.15). La investigación está separada en PR #10 `research/qwen-stage-diff`. No aflojar el criterio original.
- No hay perfil físico de etapas en el i5 ni evidencia de ancho de banda DRAM saturado, cache misses o límites térmicos.
- No hay medida comparable 128-token decode de LEPR vs llama.cpp con igual threads y sampling; no se puede equiparar los ~3 tokens/s de protocolo de 6 tokens con 25.185 tokens/s del benchmark de llama en 128 tokens y 4 hilos.
- V0003 no es todavía una optimización físicamente aceptada; CI no equivale a validación en el equipo objetivo.
- No se introdujeron threads ni kernels OpenCL/Vulkan; no había evidencia suficiente para escogerlos como siguiente paso.

## 3. Próximas decisiones dependientes de resultados

**Regreso del experimento físico:** ejecutar ambos PS del paquete Windows, revisar primero hashes, privacidad, condiciones de energía y muestras. Si V0003 conserva logits y pasa su gate físico, convertirla en referencia del siguiente backend; si falla, registrar el resultado y estudiar ISA/variabilidad térmica/overhead.

**Siguiente experimento de motor:** a partir del perfil físico de V0002, comparar el porcentaje de `attn_v`, `lm_head` y FFN; perfilar también V0003 si se necesita comprobar desplazamiento del hotspot. Sólo después elegir V0004 (LM Head Q8, pool de hilos, layout, etc.).

**Diferencial matemático:** terminar PR #10 con primera-capa matched intermediate traces y su material de evidencia, antes de proponer corrección.

## 4. Regla de cierre LLT-03

Hay suficiente feedback de CI para priorizar la siguiente decisión física: F16C es candidato prometedor, la instrumentación funciona bajo 5% overhead, y el siguiente avance sustantivo depende de ejecutar en AL-LOW-END-01. La ejecución autónoma puede aprovechar nuevas pruebas CI para cerrar PR #10, pero no conviene especular sobre GPU/driver mientras falte evidencia física. Este documento es un handoff, no prueba subjetiva de continuidad.
