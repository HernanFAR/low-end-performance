# D01 — distribución Q8, protocolo r001

**Pregunta.** ¿Qué representa exactamente el GGUF Q8_0 de Qwen3-0.6B y qué propiedades de sus bytes permiten diseñar realizaciones exactas más pequeñas o baratas?

**Entrada:** blob Ollama fijo por SHA-256, validación GGUF r002 previa. No se publica el peso. No se infiere comportamiento semántico ni se mide rendimiento de inferencia en este corte.

**Medidas:**
- Histograma de los 256 códigos de byte Q8 (índice 0..255; reinterpretar como signed int8); frecuencia de cero, -128, escala cero y escalas no finitas, entropía empírica marginal en bits/código.
- Histograma agregado de exponentes de escala half y entropía marginal de los 65536 patrones de escala. Se preservan los bits de escala, no se recuantiza.
- Anchos mínimos exactos de complemento a dos por grupos de 4/8/16/32 valores dentro de cada bloque de 32. Ancho 0 representa todo cero. Para cada grupo, el máximo ancho individual. Coste estimado: 16 bits de escala por bloque, 4 bits de descriptor por grupo, y ancho multiplicado por tamaño del grupo. Redondeo global a bytes; no incluye índices, alineación, cabeceras de tensor, código o accesos aleatorios. Es una estimación para un layout secuencial, no una realización de compresión ni prueba de aceleración.
- Comparación byte a byte de token_embd.weight y output.weight, con tamaño y tipo iguales; sólo si todos los bytes coinciden se permite considerarlos alias exactos de almacenamiento. Esto no elimina la proyección al vocabulario.
- Reportes globales y por tensor Q8_0 (no se incluyen pesos crudos). Los 28 tensores F16 y las normas F32 no forman parte del histograma Q8.

**Criterios:** pruebas independientes de casos pequeños (cero, -1, 127, -128, escalas finitas/no finitas, anchos 0..8, chunking), suma de histogramas = 32 * bloques, cada histograma de anchos suma bloques * 32/grupo, suma exponentes = bloques, suma de bytes Q8 coincide con inventario. Comprobar blob y formato. Los errores se registran. Entropía marginal no es límite para todos los codificadores, pues hay dependencias entre símbolos; una estimación de bytes no es un resultado de rendimiento. Cualquier D02 posterior necesitará referencia sin comprimir medida, roundtrip bitwise y benchmark de decodificación.

**Dependencias:** A06/A07, B01 decodificación de escalas. Propiedades físicas de la máquina aún no medidas.
