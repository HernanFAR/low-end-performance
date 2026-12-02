# Checkpoint — referencia verificada, candidato en curso

Base main: 3decec723937602244da975dbc2483cd4d90aa23. PR [#1](https://github.com/HernanFAR/low-end-performance/pull/1). Primer corte f3d0853b47e6405c736ae40d728f28efc311aea1; merge de prueba 49ce92c9e11132dbb77fc57f96ebe5a0f85bfbc8, mismo tree ba1da1c88536844e7ecf91f985f5c9302a060e23.

CI [46912110913](https://github.com/HernanFAR/low-end-performance/actions/runs/46912110913): GCC, Clang, MSVC, sanitizer success; CTest q8_oracle en cuatro jobs; colisión de run-id en tres. 81 muestras originales descargadas, ZIP hashes y hashes de samples verificados. Resultados r001 (ns/dot mediana):
| Dimensión | GCC 13.3 AMD EPYC 7763 | Clang 18.1 Xeon 6975P-C | MSVC 19.44 EPYC 9V74 |
|---:|---:|---:|---:|
| 1024 | 702.97 | 630.61 | 899.68 |
| 2048 | 1398.55 | 1268.88 | 1807.30 |
| 3072 | 2100.90 | 1895.73 | 2723.10 |

No comparar compiladores entre runners diferentes. No extrapolar al i5. Los tres checksums y hashes de fixture coinciden. IDs de artefacto 15624195195 (GCC), 15624520112 (Clang), 15624060301 (MSVC). Se implementa recuperación read-only y transporte de evidencia para archivarlos íntegramente en Git; aún no se declara archivo durable hasta confirmar commit.

| ID | Estado |
|---|---|
| A01 | verified documental, inventario r001 |
| A02 | active; fuente Ollama b12734 y patch identificados, falta bytes |
| A03/A04 | verified para corte f3d0853, GCC/Clang/MSVC y ASan/UBSan |
| A05/A09 | active, r001 medido y colisión probada; archival y diferencial GGML pendientes |
| B01/B02 | active, half decoder y dot escalar verificados; cuantizador pendiente |
| C01 | active, v0002 widening AVX2 y r002 pareado definidos después de baseline r001; pendiente CI |
| A06 | ready; lector GGUF acotado próximo |
| demás | consultar grafo |

Consultados procedimientos Development de verificación y CI. No se encontró documento exacto autonomous-execution. Mantener PR abierto; no merge automático. Siguiente: verificar r002, preservar muestras raw de ambos cortes en results/, luego A06/A07/A08 y cuantización de activaciones. No afirmar speedup físico.
