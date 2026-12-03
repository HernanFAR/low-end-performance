# LEPR — primer benchmark físico pareado escalar vs AVX2, r002

**Equipo:** AL-LOW-END-01, Intel Core i5-8265U (4c/8t), Windows 11 Pro build 26200, modo Performance. Fecha de ejecución 2026-12-03 UTC. **Dos ejecuciones independientes y diez pares alternados.** Ejecutado físicamente por Hernán; inspección y procesamiento de evidencia por Limen.

## Procedencia y configuración

- ZIP exterior recibido: `results-local(1).zip`, SHA-256 `2de62f3ede747d14ddc8ac765a3fecee4d6512cbccfba72188db2bf1ba4c05ff`; contiene ambos runs y sus ZIP individuales byte-idénticos a los directorios.
- Model GGUF Q8_0 SHA-256 `31db9797248620627b127c47c75caa76ec2ce9b7de9dc0f2faca02ba59615818`.
- `source_commit=5e6212bc8119ef8a59e726a2106aba7ca0768215` (merge de GitHub CI de PR #8 HEAD `90bf2941db9c0877841db882463e8221b3ac8c6d` sobre base `4d4ef2e25b3d15cacc68213d6393df1101ee8000`). Compilación Windows x64 del workflow `47031241601`, artefacto `15683347862`.
- Ejecutable SHA-256 `77ADAF564292A1D1786C535E97D33448DCAEF465F8FB92C979516998380351E1` (hash declarado en ambos manifests).
- Protocolo: 6 tokens `[151644,872,198,9707,0,151645]`, un hilo, capacidad de contexto 128, cinco pares AB/BA y un par de calentamiento por ejecución, dos contextos separados, logits completos, sin sampler.
- El script verifica los bytes del modelo, mide los dos backends en la misma ejecución y comprueba igualdad de huella FNV64 y suma de logits por posición. Estas comprobaciones son **consistencia observada**; FNV64 no es prueba criptográfica de igualdad de todos los bytes.

## Resultados medidos

| Run | Mediana ratio pareado | Pares favorables | Mediana escalar por 6 tokens | Mediana AVX2 por 6 tokens |
|---|---:|---:|---:|---:|
| `20261203T040311Z-5ee415d9b4bb4649ba814277904f5e08` | **2.518319×** | 5/5 | 4.964362 s | 2.006365 s |
| `20261203T040545Z-5dbaf3459faa4e7b924fde3d4ce25244` | **2.452402×** | 5/5 | 4.894178 s | 1.993494 s |

Por pares, sin selección de resultados:

| Run | Pair 0 | Pair 1 | Pair 2 | Pair 3 | Pair 4 |
|---|---:|---:|---:|---:|---:|
| 04:03:11Z | 2.668696× | 2.447355× | 2.450865× | 2.528230× | 2.518319× |
| 04:05:45Z | 2.618446× | 2.537367× | 2.452402× | 2.450920× | 2.417768× |

Las diez comparaciones cumplieron el gate predefinido (al menos 4/5 pares favorables por ejecución; mediana ≥1.05×). **Mediana exploratoria de los 10 ratios: 2.485360×**, no sustituye las dos medianas independientes. Entre las diez secuencias medidas por backend: mediana escalar `4.945838 s` y AVX2 `1.995866 s`, equivalentes a aproximadamente **1.21 vs 3.01 tokens/s** bajo este protocolo corto. No equivalen directamente a los 128 tokens generados por llama-bench, ni al antiguo protocolo scalar `r001`.

## Integridad verificada

| Run | Samples | SHA-256 samples.jsonl | SHA-256 ZIP interno |
|---|---:|---|---|
| 04:03:11Z | 60 | `05bc2d8d7555235b5e2779df601588756eaa95c7ffdf646d60d42bdceb7eafa0` | `5dda27dca992ae13a3165084b8a600f38eeff48fcd329524208aec6834685763` |
| 04:05:45Z | 60 | `781406d34566ef8b8d3a742d267f12f4fec42a3ce8ffa985a55f72671c998a45` | `bba7208cdd918edbce83ed059482531f1942164e4818d25a4c9a7249c8690877` |

Ambos `summary.json` informan `status=completed`, `accepted=true`, `bitwise_logits_equal=true`, `exit_code=0`. Se comprobaron localmente los 120 registros JSONL, identidad de tokens, pares completos, segundos positivos y finitos, checksums de resultados y bytes de los miembros ZIP internos. `stderr.log` es vacío en ambos.

**Estado de archivo (actualizado el 2026-12-03):** ambos ZIP originales están publicados en `evidence/append-only:results/physical/al-low-end-01/qwen-paired/r002/`. Se verificaron sus SHA-256, tamaños y Git blob SHA1 contra las capturas: primera ejecución blob `97d29d8e4e08f41c9ec5143b9340e2f5bb68d469` (2815 bytes); segunda `f0251469df1756dd943b5bbee7ab461b684f7334` (2820 bytes). La observación original «pendiente de subir» quedó supersedida por esa comprobación. Los ZIP de origen ya son evidencia primaria recuperable desde la rama.

## Interpretación y límites

Esta es evidencia **física**, a diferencia de los dos benchmarks anteriores del runner GitHub (1.92× y 1.62×). La mejora AVX2 está sustentada en 10/10 comparaciones sobre el mismo hardware y modelo. No demuestra causalmente por sí sola cuál componente del runtime domina tiempo, ni cambia la divergencia numérica original respecto de llama.cpp. No hay telemetría de temperatura/frecuencia instantánea; el modo Performance consta en el manifiesto. No borrar nunca corridas ni un resultado desfavorable.
