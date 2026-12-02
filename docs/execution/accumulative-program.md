# Programa acumulativo de realización — Low-End Performance

Fecha: 2026-12-02. Responsable: Limen, Development. Repositorio: HernanFAR/low-end-performance.

## Mandato

Realizar todo lo que sea posible con el cómputo disponible, sin reducir alcance o profundidad para intentar completar un turno. La interrupción es un checkpoint, no el fin del proyecto. Continuar en turnos posteriores desde evidencia verificable. Ordenar por inversión marginal, dependencias y reutilización de componentes. No excluir compiladores ni drivers por complejidad. C17 como lenguaje propio principal; C ABI; ensamblador y lenguajes de shaders cuando proceda. Dependencias upstream pueden estar escritas en C++, Rust u otros lenguajes; no reescribirlas por pureza. Sin C# ni NativeAOT en esta realización.

Fuentes: docs/research/qwen3-0.6b.md (histórica; sus propuestas C# quedan supersedidas por este plan); diagnóstico local 2026-12-02 y CPU-Z; documentación y fuentes fijadas de Qwen, GGML, llama.cpp, Intel y Mesa. Consultar procedimiento de ejecución autónoma VSlices si está disponible, sin inventarlo.

Objetivo físico: i5-8265U Whiskey Lake C0, 4c/8t, AVX2/FMA3, microcódigo 0xDE, L1D/L1I 32 KiB por núcleo 8-way, L2 256 KiB/core 4-way, L3 6 MiB 12-way, UHD 620 GT2, driver 27.20.100.9749, 16 GiB DDR4 dual-channel confirmado 2394 MT/s, dos módulos 8 GiB single rank Micron, 17-17-17-39 tRFC420 CR2T, MX500 SATA 1 TB, Windows 11 Pro 26200. Ollama 0.40.19 reconoce Vulkan pero excluye iGPU. Q8_0 prioritario, SHA256 declarado 31db9797248620627b127c47c75caa76ec2ce9b7de9dc0f2faca02ba59615818; FP16 secundario bc2421370aa09f86eedd8e57e5b5ff3d1200f4638623c749c2ec820c3b5bff97. Verificar bytes. Baseline histórico Q8 mediana 28.41 t/s, no controlado.

## Grafo de trabajo

Inversión B/M/A/X = baja/media/alta/extrema, relativa al conocimiento acumulado. Dependencias son habilitantes, no barreras rígidas: una tarea puede dividirse en subrealizaciones y avanzar con referencias independientes. Revisar inversión según evidencia. No declarar una tarea completa sin sus pruebas.

| ID | Realización | Inversión | Dependencias |
|---|---|---|---|
| A01 | Inventario físico saneado y procedencia | B | - |
| A02 | Fijar upstream y checkpoint | B | - |
| A03 | C17/CMake/GCC/Clang/MSVC | B | - |
| A04 | CI, sanitizers, artefactos | B | A03 |
| A05 | Contrato de experimentos/resultados | B | A03 |
| A06 | Lector GGUF seguro e inventario | M | A03 |
| A07 | Descarga y hash de pesos | B | A02,A06 |
| A08 | Baseline GGML/llama.cpp | M | A02,A04,A07 |
| A09 | Pruebas diferenciales y microbenchmarks | M | A04,A05,A08 |
| A10 | Desensamblado y análisis estático | M | A03,A04 |
| B01 | Q8_0, FP16, FP32 | B | A06 |
| B02 | Dot y cuantización escalar | B | B01,A09 |
| B03 | MatVec/MatMul de referencia | M | B02 |
| B04 | RMSNorm, SiLU, RoPE, Softmax | M | A09 |
| B05 | GQA y KV cache | M | B03,B04 |
| B06 | SwiGLU | B | B03,B04 |
| B07 | Capa transformer | M | B05,B06 |
| B08 | Forward Qwen completo | A | B07,A07 |
| B09 | Tokenización/sampler | M | A08 |
| B10 | Generación y comparación logits | A | B08,B09 |
| C01 | Dot AVX2/FMA | B | B02 |
| C02 | F16C | B | B01 |
| C03 | Kernels 1024/2048/3072 | M | C01,C02 |
| C04 | Unrolling/acumuladores | M | C03 |
| C05 | Repacking Q8 | M | C03 |
| C06 | Tiling cachés | M | C05 |
| C07 | Thread pool/filas | M | B03 |
| C08 | Fusión QKV/Gate-Up | A | B07,C05 |
| C09 | ASM x86 | M-A | C03,A10 |
| C10 | Plan de buffers | A | B08 |
| C11 | LM head | M | B08,C03 |
| C12 | Motor Whiskey Lake | A | C validados |
| D01 | Histogramas, entropía, escalas | B | A07 |
| D02 | Compresión reversible | M | D01 |
| D03 | Descompresión fusionada | A | D02,C03 |
| D04 | Captura de activaciones | M | A08 |
| D05 | Contribuciones SwiGLU | M | D04 |
| D06 | Estabilidad temporal/bloques | M | D05 |
| D07 | Layout por actividad | A | D06,C05 |
| D08 | Sparsity con presupuesto de error | A | D05,D07 |
| D09 | Sensibilidad de capas | M | D04 |
| D10 | Sensibilidad KV | M | D04 |
| D11 | LM head condicionado por gramática | A | B09,C11 |
| D12 | Decodificación especulativa | A | B10 |
| D13 | Regresión semántica de intervenciones | A | D04,A09 |
| E01 | Capacidades Gen9 | B | A01 |
| E02 | Vulkan C | M | A03 |
| E03 | SPIR-V/Lavapipe | M | E02 |
| E04 | Buffers/sincronización | M | E02 |
| E05 | Reducciones/RMSNorm GPU | B | E03,B04 |
| E06 | MatVec Q8 GPU | M | E03,B02 |
| E07 | MatMul prefill GPU | A | E06 |
| E08 | GQA/Softmax GPU | A | E05,B05 |
| E09 | SwiGLU GPU | M | E06,B06 |
| E10 | Capa Vulkan | A | E07,E08,E09 |
| E11 | OpenCL alternativo | A | B07 |
| E12 | DirectCompute C ABI | A | B07 |
| E13 | Comparación funcional backends | M | E disponibles |
| F01 | Fijar herramientas IGC/OCLOC/IGA legacy y probar compilación offline | M | E01,A04 |
| F02 | Corpus de kernels y desensamblado GEN ISA | M | F01,E05,E06 |
| F03 | Modelo de instrucciones, registros y restricciones Gen9 | M | F02 |
| F04 | IR mínima de operaciones tensoriales y lowering | M | B07,C03,E06 |
| F05 | Generación especializada C/AVX2/SPIR-V | A | F04 |
| F06 | Análisis de liveness y presión de registros | A | F03,F04 |
| F07 | Optimizaciones y generación vISA/GEN ISA experimental | A | F06,F01 |
| F08 | Compilador Qwen por dimensiones/layout | A | F05,F07 |
| F09 | Experimentos de modificación de IGC | A | F02,F07 |
| G01 | Modelo de costes por operación y recursos | M | A09,C03,E06 |
| G02 | Planificador estático por fase CPU/GPU | M | G01,B10,E10 |
| G03 | ABI de buffers, residencia y coherencia | A | E04,G02 |
| G04 | Planificador adaptativo CPU/GPU | A | G03 |
| G05 | Prefill GPU/decode CPU y verificación KV | A | G02,G03 |
| G06 | Runtime heterogéneo completo | A | G04,G05 |
| H01 | Reconstrucción Mesa HASVK/i915, WDDM, Dozen, Intel Compute Runtime | M | E01,F01 |
| H02 | Matriz de extensiones y compatibilidad de drivers | M | H01,E02 |
| H03 | Compilar Dozen y probar ruta funcional cuando disponible | A | H01,E03 |
| H04 | Aislar interfaces de memoria/submission/sync de HASVK | A | H01 |
| H05 | Adaptador mock de interfaces de kernel y pruebas | A | H04 |
| H06 | Investigar portabilidad a Windows y prototipo user-mode | X | H05,F07 |
| H07 | Driver de cómputo específico: contrato y prototipo aislado | X | H06,G03 |
| H08 | Driver WDDM/KMD experimental: estudio, compilación, pruebas mock | X | H07 |
| H09 | Validación física del driver en entorno aislado y recuperable | X | H08,I04, autorización específica |
| I01 | Paquete Windows x64 de benchmarks reproducibles | M | A05,A08 |
| I02 | Runner local de trabajos explícitamente autorizados | A | I01 |
| I03 | Laboratorio Docker/CI para toolchains, mocks y pruebas funcionales | M | A04,F01 |
| I04 | Protocolo de pruebas físicas y recuperación | M | A01,I01 |
| I05 | Medición física CPU/GPU y contadores | M | I04, acceso físico |
| I06 | Regresiones físicas y calibración scheduler | A | I05,G01 |

## Política de selección

Elegir una tarea habilitada de bajo coste marginal y alta capacidad habilitante; si hay empate favorecer la que reduzca mayor incertidumbre. Alternar ramas cuando haya espera de CI. Completar una unidad verificable antes de multiplicar variantes. No imponer cuotas de tareas ni fechas de entrega. Si una tarea exige hardware, dejarla en awaiting-physical y continuar con compilación, modelos, mocks, pruebas matemáticas u otras ramas. El objetivo final incluye todas las familias, sujeto a evidencia y viabilidad, no sólo las primeras. Los drivers completos son horizonte legítimo, no promesa de éxito ni permiso de modificar el equipo.

## Garantías y ejecución

C ABI pequeño y contratos de datos verificables; preferir implementaciones independientes y atribuir/licenciar código reutilizado. CMake, compiladores nativos, tests, sanitizers y runners estándar gratuitos. Fijar revisiones y hashes; evitar dependencias flotantes y no usar runners de pago. No publicar prompts, rutas privadas ni seriales. Diferenciar igualdad de bytes, equivalencia matemática con tolerancia, equivalencia de sampling y aproximación semántica. CI no prueba velocidad del i5 ni compatibilidad física Gen9. Lavapipe no emula microarquitectura Gen9. Compilación offline no garantiza aceptación de binarios por driver Windows. No instalar drivers, desactivar seguridad, modificar BIOS ni ejecutar código remoto sobre el equipo sin autorización específica. No vincular un runner público al computador personal.

## Política obligatoria — Benchmark-first y evidencia append-only

Determinación incorporada el 2026-12-02 por solicitud expresa de Hernán. Prevalece sobre cualquier orden de tareas anterior que permita optimizar antes de establecer referencia y medición.

- Antes de modificar una realización medible, fijar contrato, hipótesis, workload, referencia, protocolo, métricas, tolerancias numéricas y criterios de aceptación. Ejecutar y conservar baseline antes del candidato. Si no existe realización previa, establecer oracle independiente y benchmark de referencia mínimo primero. Si falta hardware físico, separar benchmark funcional/CI de benchmark físico pendiente: no inventar una comparación.
- Cada variante tiene identidad estable e independiente, revisión de código y relación de ascendencia. Conservar V0001, V0002, etc. como realizaciones recuperables por commit inmutable y manifiesto; no sustituir una variante publicada por otra bajo el mismo identificador. Las variantes coexistirán cuando sea útil para comparación directa. Los cambios del harness, workloads, oracle, tolerancias y esquema también tienen versiones independientes.
- Cada ejecución genera un run-id nuevo (fecha UTC + identificador único), aun si repite exactamente la variante. Nunca sobrescribir resultados, logs, muestras crudas, manifiestos, binarios de referencia ni evidencia negativa. Una corrección genera nueva revisión enlazada con supersedes/reason; no elimina la anterior. Un checkpoint o índice mutable puede apuntar a la evidencia nueva, pero no es evidencia primaria.
- Estructura inicial: benchmarks/<suite>/<revision>/ (contrato y workloads); experiments/<experiment-id>/variants/<variant-id>/ (manifiesto e hipótesis); results/<experiment-id>/<variant-id>/<run-id>/ (manifest.json, samples.jsonl, summary.json y referencias de artefactos). Los nombres son propuesta de realización y pueden evolucionar mediante migración trazable. No reutilizar un path de run. Validar colisiones y hashes en CI; crear registros de forma exclusiva y fallar ante conflicto.
- El manifiesto registra commit, variante padre, revisión de benchmark y oracle, hashes de entradas/pesos/binarios, toolchain y flags, hardware, ISA, SO, backend, threads, afinidad, contexto, warmup, repeticiones, orden y condiciones observables. Registrar unidades, distribución de muestras y errores. Conservar datos originales además de resúmenes derivados. Separar correctness, rendimiento, memoria, energía y calidad semántica; no seleccionar sólo muestras favorables.
- Comparar variantes bajo protocolo compatible y entorno comparable; si cambia el benchmark o entorno, repetir baseline y candidato con nuevos run-id. No combinar sin advertencia mediciones de runners distintos. Las ejecuciones CI son evidencia de esos runners, no de AL-LOW-END-01 ni de Gen9 físico. Lavapipe sólo verifica funcionalidad. Registrar resultados fallidos, regresiones y ejecuciones incompletas.
- Preservar evidencia pequeña versionada en Git. Para artefactos grandes utilizar almacenamiento direccionado por contenido y duradero cuando esté disponible y autorizado; registrar SHA256, tamaño, procedencia y ubicación. Los artefactos temporales de Actions tienen retención finita y no constituyen archivo permanente. Si no hay almacenamiento duradero, declarar la limitación y conservar al menos manifiestos y muestras pertinentes sin fingir recuperación del binario. No subir pesos o datos privados innecesariamente.
- Gate: ninguna variante se declara optimización aceptada sin evidencia diferencial de corrección y mejora según criterio preestablecido. Las aproximaciones requieren protocolo semántico separado. Un resultado negativo sigue siendo una realización experimental válida y permanece disponible.
- A05/A09 incorporarán este contrato desde su primera realización. Las tareas posteriores deberán reutilizarlo; no crear infraestructuras de benchmark incompatibles sin razón registrada. No es necesario medir rendimiento de documentos o tareas puramente infraestructurales: definir pruebas de aceptación pertinentes antes de realizarlas.

## Continuidad

Mantener docs/execution/checkpoint.md con estado por ID (ready/active/verified/blocked/awaiting-physical), commits, PR, CI, artefactos, resultados negativos, decisiones y próxima acción exacta. Actualizar al finalizar unidades y antes de interrupción cuando sea posible. Reanudar leyendo checkpoint, inspeccionando Git y CI reales; no repetir trabajo verificado. Si herramientas impiden observar CI, declarar estado no verificado. No fingir trabajo asíncrono: un turno activo es necesario, los workflows ya lanzados pueden finalizar independientemente.

## Bootstrap de inicio/reanudación

Responsable Limen. Modalidad ejecución autónoma long-shot, sin presupuesto temporal como criterio de alcance. Leer este programa, la investigación Qwen y el checkpoint si existe. Reconstruir estado real del repositorio y fijar fuentes. Implementar sucesivamente tareas habilitadas de acuerdo con la política de selección y benchmark-first append-only; utilizar PR, CI, evidencia y checkpoints. Resolver decisiones reversibles autónomamente. Avanzar hasta que el cómputo o herramientas impidan continuar; no cerrar prematuramente por haber obtenido una demo, ni sacrificar rigor para terminar más IDs. En la próxima conversación reanudar desde el checkpoint. El usuario no necesita estar presente para decisiones reversibles. Esta revisión constituye planificación, no evidencia de implementación.
