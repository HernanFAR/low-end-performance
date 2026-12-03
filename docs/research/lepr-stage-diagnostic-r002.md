# LEPR — observaciones de primera capa contra llama.cpp, r002

Fecha: 2026-12-03, Limen (Development). **Estudio diagnóstico, no corrección**. PR #10 `research/qwen-stage-diff` derivado del escalar Qwen3-0.6B. Upstream fijado `ggml-org/llama.cpp@52f6e0247a5a7b0aecaa8e70ac128f6942899c4c`; mismo GGUF Q8_0 SHA256 `31db9797248620627b127c47c75caa76ec2ce9b7de9dc0f2faca02ba59615818`.

## Evidencia primaria archivada

1. `results/qwen-stage-diff/r002/ci-47042397193-1-stage/`: intento original fallido; captura interrumpida por callback duplicado `Qcur-0`, solo 1 registro de salida; `stderr.log` íntegro 202167 bytes, manifest y summary exactos; archivo fuente Actions 15689695584 y SHA256 `7fd8f88184425fdb0d9c5e7df4157d1053ae8cca2a1f5b3be811681283799236`. No comparar este fracaso de instrumentación con éxito numérico.
2. `results/qwen-stage-diff/r002/ci-47043211093-1-stage/`: intento posterior con captura nativa **exit0, 20 observaciones** (10 stages ×2 tokens), resumen original, salida de logs íntegra 202044 bytes. Workflow Actions `47043211093` está rojo **sólo porque el exportador rechaza stderr >65536 bytes**, no por la prueba de etapas. SHA256 del artefacto ZIP `af6a0f92db66a734f09b07410d23edb05f5ae1112ba94c02372676f4bbc19f63`. El archivo fuente está preservado byte por byte en Git, incluyendo el log completo y una procedencia que indica la limitación del exportador.

## Resultado por etapa

Errores relativos L2 comparados con tensors upstream del mismo nombre; P0 token151644, P1 token872, layer0:

| Etapa | P0 | P1 | Observación |
|---|---:|---:|---|
| `attn_norm` | 2.63e-8 | 4.01e-8 | prácticamente idéntico |
| `Qcur_normed` | 9.88e-8 | 1.29e-7 | prácticamente idéntico |
| `Kcur_normed` | 7.35e-8 | 6.37e-8 | prácticamente idéntico |
| `Vcur` | 2.58e-4 | 2.00e-4 | diferencia pequeña; callback upstream repetido 1/2 veces |
| `Qcur` post-RoPE | 2.925 | 7.009 | **no concluyente**: callback repetido 2/4 veces; selección primera ocurrencia |
| `Kcur` post-RoPE | 25.698 | 65.231 | **no concluyente**: callback repetido 2/4 veces; selección primera ocurrencia |
| `ffn_inp` | 0.001951 | 0.001409 | primera diferencia sustancial en un punto de salida observada estable |
| `ffn_norm` | 0.001853 | 0.001350 | amplificación posterior |
| `ffn_out` | 0.006951 | 0.006853 | amplificación posterior |
| `l_out` | 0.004988 | 0.004643 | salida post-residual de capa0 |

**Punto metodológico:** los grandes errores reportados en los nodos nombrados `Qcur` y `Kcur` post-RoPE son incompatibles en orden de magnitud con sus salidas normalizadas anteriores y con el pequeño error de `ffn_inp`. Como el grafo del upstream reutiliza nombres y llama varias veces a los callbacks, **no se debe concluir que RoPE está roto** a partir de la primera ocurrencia. Necesitamos un nuevo experimento que conserve todas las ocurrencias y compruebe invariantes de norma/shape antes de elegir el tensor comparable.

**Hipótesis todavía abierta:** las diferencias pequeñas de `Vcur` (matvec F16 y redondeos), el producto Q/K de atención y la gestión de KV/cálculos de probabilidad podrían contribuir a las diferencias en `ffn_inp`. Esta captura NO identifica por sí sola la primera operación causal; tampoco implica que todos los tokens del modelo se comporten igual. No alterar gate histórico r001 ni declarar equivalencia semántica.

## Siguiente realización sugerida

Una versión r003 que registre el primer y último callback por nombre, ocurrencia y forma; preserve el tensor anterior y verifique que RoPE conserva normas por cabeza en el mismo token antes de realizar una comparación vectorial. Alternativamente añadir una captura después de la atención (antes del residual) en C y en upstream para aislar GQA y proyección O. Conservar raw logs comprimidos de manera reversible, o un puente de exportación que acepte stderr grandes, sin trucar la evidencia.

**Separación de responsabilidades:** el plan F16C V0003 está en PR #9, su salida numérica propia se compara contra V0002. Este diagnóstico PR #10 no modifica los kernels AVX2, no afecta el resultado de rendimiento y no requiere acceso físico. 
