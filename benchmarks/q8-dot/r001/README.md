# q8-dot r001 — protocolo fijado antes de variantes optimizadas

## Contrato

Entrada: dos secuencias de bloques de 34 bytes, cada uno con escala IEEE-754 binary16 little-endian (2 bytes), seguida de 32 enteros con signo codificados en complemento a dos (32 bytes). Dimensión múltiplo de 32. Escalas finitas. Se admiten todos los valores de -128 a 127 para probar robustez, aun cuando el cuantizador de referencia normalmente produce [-127,127]. No tratar el caso -128 como una optimización válida bajo una precondición no comprobada.

Función matemática: sum_b (scale_x[b] * scale_y[b] * sum_i qx[b,i]*qy[b,i]). Retorno double. El oráculo independiente recorre los 32 pares descuantizados en long double, con decodificación binary16 por ldexp. Tolerancia absoluta: 1e-12 * max(1,sum(abs(terms))). Se exige además que los productos enteros por bloque sean exactos. No es contrato bitwise de acumulación FP32 de GGML: la futura referencia GGML deberá medir sus diferencias bajo una revisión propia y declarar su precisión.

## Cargas sintéticas

Tres dimensiones reales de proyección Qwen: 1024, 2048 y 3072. 512 filas de pesos, una activación reutilizada; 8 pasadas por muestra, 2 de warmup, 9 muestras. xorshift32, estado inicial 0x8159a4d3 XOR dimensión; consumo definido por fixture.c. Incluye -128, escalas de signo y magnitud variados, sin Inf/NaN. Las entradas se identifican por hash FNV-1a de bytes, y el manifiesto registra SHA-256 del generador y del ejecutable. El hash no criptográfico de la entrada no sustituye SHA-256 de pesos reales. Sin aleatoriedad ambiental.

Se mide tiempo monotónico de pared sólo del recorrido de filas, incluidos dot y acumulación checksum; se excluyen creación de fixture, warmup, oracle y salida. Una llamada externa por fila (sin LTO); no comparar con otra revisión sin registrar flags. Peso lógico por pasada = rows * dimension/32 * 34. No confundir con tráfico DRAM medido: el working set puede caber en LLC. No es benchmark de inferencia/token.

## Aceptación

Primero: CTest sin fallos; las 65536 representaciones half se prueban contra el oráculo; 65536 pares int8, cero, extremos y múltiples tamaños. Todas las muestras deben tener duración positiva, checksum finito y mismo checksum por carga. Conservar muestras sin filtrar y mediana. El runner rechaza directorios existentes. v0001 es referencia, no mejora. Una variante posterior requiere prueba diferencial y repetición de baseline en entorno comparable; ningún speedup CI equivale a resultado físico. Antes de seleccionar una variante optimizada, medir pares intercalados y fijar criterio de mejora frente a ruido. Este primer protocolo no acepta mejoras, sólo establece referencia.

Evidencia: manifest.json, samples.jsonl, summary.json, stderr.log. Cualquier error o ejecución incompleta se registra y no reutiliza run-id. Las capturas CI son temporales hasta su publicación durable.
