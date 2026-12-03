# LEPR V0003 — hipótesis predeclarada: F16C para la proyección V

**Determinación experimental previa a la implementación.** Estado: candidato, **sin resultados**. Parent funcional: `research/qwen-avx2` (`90bf2941db9c0877841db882463e8221b3ac8c6d`), variante V0002. No modificar V0001, V0002 ni sus benchmarks r001/r002.

## Evidencia que justifica elegir el candidato

En `qwen-profile/r001/ci-47041452278-1-profile` (runner Ubuntu, GGUF exacto, cinco pares contra control sin perfil) la fase `attn_v` consumió **46.3696% del wall time**, `lm_head` 14.0231% y las tres proyecciones FFN 24.34%. Overhead mediano del instrumento ~0.9991×, gate <=1.05 aprobado y salidas idénticas. La proyección `attn_v` del modelo está codificada en F16 y la V0002 sólo acelera Q8_0; por ello cae al cálculo escalar, que convierte medio precision a FP32 por software en cada fila y suma productos en FP64. La hipótesis está sustentada por perfil, pero **aún falta confirmar su estabilidad en una segunda ejecución independiente** antes de asignar un impacto esperado definitivo.

## Hipótesis, mecanismo y cambios permitidos

Especializar F16 MatVec mediante AVX2+F16C para convertir grupos de ocho pesos/activaciones y multiplicarlos en FP32, manteniendo **exactamente la misma secuencia de acumulaciones FP64** por fila que `lep_matvec`. Para dos operandos F16 finitos, el producto tiene a lo sumo 22 bits de significando: puede representarse exactamente en FP32, evitando introducir una fuente de redondeo respecto del producto escalar en FP64. Esa equivalencia **debe verificarse**, no asumirse.

- Introducir `LEP_QWEN_AVX2_F16C` como backend explícito y separado. El backend antiguo V0002 continúa intacto y seleccionable.
- `lep_cpu_f16c()` detecta CPUID + OSXSAVE para impedir ejecución de instrucciones no soportadas. AVX2 sin F16C conserva la ruta V0002.
- F16 MatVec convierte pesos en grupos de 8, cuantiza el vector de entrada una vez por llamada conforme al contrato previo y mantiene el orden de la suma en double.
- Q8_0 continúa utilizando el mismo dot AVX2 y F32 continúa con el backend escalar. C17, C ABI, MSVC/GCC/Clang, sanitizer.

## Protocolo de aceptación r003 (fijado antes del código)

- Mismo GGUF SHA256 `31db9797248620627b127c47c75caa76ec2ce9b7de9dc0f2faca02ba59615818`, seis tokens `[151644,872,198,9707,0,151645]`, contexto 128, 1 thread, mismo runner en cada pareja; warmup 1 y cinco AB/BA, logits completos.
- Corrección: salidas FP32 **idénticas byte a byte** para cada token entre V0002 y V0003, además de F16 MatVec sintético con valores normales, subnormales, +/-0 y entradas no finitas rechazadas. No aceptar una mejora que modifique los logits sin un protocolo semántico independiente.
- Rendimiento: ≥4/5 pares favorables y mediana ratio V0002/V0003 ≥1.05 en cada uno de **dos runs independientes**. Una sola corrida positiva es indicio, no confirmación. Un negativo queda publicado con sus muestras sin alterar criterios.
- No atribuir rendimiento de CI a AL-LOW-END-01. Empaquetar benchmark físico sólo si las comparaciones de CI respaldan el siguiente paso. No modificar equipo físico ni CI de pago.
- Runs r003 en `results/qwen-paired/r003/<run-id>/`, evidencia append-only, evitando colisiones. Mantener r002 archivado.

## Preguntas que decidirá el resultado

¿Acaba V0003 eliminando mayormente el coste de `attn_v`? ¿Pasa a dominar `lm_head`? ¿El control de overhead y el tiempo total permiten atribuir una mejora al backend F16C? Tras la comparación pareada, repetir perfil de V0003 en revisión de experimento nueva si se necesita respuesta causal; no reutilizar r001.
