# AL-LOW-END-01 — evidencia física

Repositorio: `HernanFAR/low-end-performance`. Rama documental: **`evidence/append-only`**. Este directorio no contiene artefactos generados en GitHub Actions: corresponde exclusivamente a ejecuciones realizadas en el computador físico AL-LOW-END-01, y recibidas de Hernán.

## Dónde subir

**Subir los ZIP originales en [incoming/](incoming/)** mediante GitHub → Add file → Upload files, seleccionando la rama `evidence/append-only`. No sustituir un ZIP existente ni reutilizar un nombre de ejecución. Posteriormente, indexar y, si procede, extraer los datos en las carpetas específicas del experimento.

Carpetas previstas:
- [qwen-forward/r001/](qwen-forward/r001/): baseline del motor escalar; dos ejecuciones.
- [characterization/r001/](characterization/r001/): CPU, Q8, OpenCL/D3D y Vulkan; dos ejecuciones.
- [llama-reference/r001/](llama-reference/r001/): llama.cpp b12734 CPU-only; una ejecución.
- [incoming/](incoming/): recepción de paquetes originales, nunca sobrescribir ni reinterpretar.

## Índice de paquetes disponibles para subir

| Experimento | Archivo original | SHA-256 del ZIP |
|---|---|---|
| Forward escalar (2 ejecuciones) | `r001.zip` | `752ce8864867eedeee25bd60004f6577c51117414826f9c8cadd86e1556f1be4` |
| Caracterización, primer intento (Vulkan interrumpido) | `20261202T235229Z-97c41024e8ab4be8abc5526a8108b8fb.zip` | `91335f7ab26e25ebd1579874be51d6d4a362fe5533c2373e6675e1c4fec5bed3` |
| Caracterización, segundo intento (Vulkan completado) | `20261202T235328Z-2308f18080404e2e8ef3ed03b2ce08b1.zip` | `fb6d50e78b3ccce67c17d009676e6630b17f345ad8432ae177b91af65f55cbbe` |
| llama.cpp referencia física (1 ejecución) | `results-local.zip` | `34087889b94a02b9206241f87501c7183ca6f80a28b76302bdbd80efb970ce4e` |

Estos hashes fueron calculados sobre los ZIP recibidos; **su existencia en la tabla no significa que los ZIP ya estén subidos**.

## Reglas de procedencia e integridad

1. Conservar los ZIP originales byte por byte, incluso cuando una ejecución haya fallado. No sustituir resultados fallidos por resultados nuevos.
2. Registrar `run_id`, revisión exacta del código, modelo y hash SHA-256. Los nombres relativos internos no son prueba de identidad: inspeccionar manifest.
3. Para cada experimento, conservar `manifest.json`, muestras, salidas de stdout/stderr y resúmenes, sin recalcular ni sobrescribir los originales.
4. **Privacidad:** antes de publicar datos en este repositorio público, revisar rutas de usuario, información de hardware, variables de entorno, extensiones del driver y datos de identificación. En particular, `results-local.zip` incluye una ruta `\\Users\\...\\.ollama\\...` en la salida de llama.cpp. Si se requiere publicación abierta sin esa ruta, conservar el original de manera privada y subir una derivación anonimizada con manifest que registre el hash del ZIP fuente. No presentar una derivación como original byte a byte.
5. No publicar GGUF, pesos, tokens de autenticación, dumps de memoria o archivos binarios de los modelos.
6. Los informes y comparaciones derivados deben apuntar al `run_id` y al SHA-256 de cada archivo fuente, y distinguir inferencias de mediciones.
7. Los cuatro ZIP de la tabla son los que el usuario ya había compartido. Los artefactos de CI permanecen organizados por separado bajo `results/`.

## Limitación actual

No se realizó carga automática de estos ZIP a GitHub en esta operación. Este commit crea una superficie explícita y navegable para cargarlos, conservarlos e indexarlos sin alterar la evidencia histórica.
