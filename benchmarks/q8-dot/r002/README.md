# q8-dot r002 — comparación pareada v0001/v0002

Precondición: referencia r001 ejecutada en CI 46912110913, verificada mediante tres archivos ZIP y sus hashes. Se conserva r001 sin cambios.

Mismo contrato matemático double y dominio completo int8, mismas dimensiones y generador de r001: 1024/2048/3072, 512 filas, 8 pasadas. Dos warmups de cada variante. Nueve pares por dimensión, orden AB en pares pares y BA en pares impares, A=v0001 y B=v0002. Cronometrar cada recorrido completo; no incluir creación del fixture, warmup ni escritura de resultado. Misma ejecución, mismo binario, mismos datos. Compilar candidato en TU separada con AVX2, sin LTO ni fast-math; comprobar ISA/OS antes de llamar. Benchmark anterior no se compara como si fuera pareado.

Candidato v0002: ampliar dos grupos de 16 bytes con signo a int16 y usar VPMADDWD, acumular int32. Rango máximo de suma por bloque 32*128*128 = 524288; no saturación. Escalas y acumulación double idénticas a v0001. No se presupone speedup.

Aceptación de correctitud: pruebas exhaustivas de pares int8, patrones alternados y aleatorios desalineados, equivalencia exacta con escalar para fixtures; mismo checksum por par y hash de entrada. Si no hay AVX2, declarar unsupported, nunca llamar al kernel. Aceptación **sólo en ese runner**: mediana de ratios A/B > 1.05 y al menos 8 de 9 ratios > 1 en cada dimensión. Reportar las nueve razones y mediana por dimensión; una regresión no invalida la evidencia ni obliga a eliminar variante. Criterio físico independiente pendiente.

El directorio de comparación almacena conjuntamente los datos de ambas variantes, identificadas en cada muestra, para conservar la relación pareada. No sobrescribir.
