# Auditoría de privacidad — evidencia física AL-LOW-END-01, r001

Fecha: 2026-12-02/03 (UTC). Alcance: cuatro archivos ZIP originales presentes en `results/physical/al-low-end-01/incoming/`. Comparación de los blobs públicos con los paquetes recibidos: **4/4 idénticos por Git blob SHA-1**. La auditoría analizó los archivos internos y, cuando correspondía, un ZIP anidado.

## Resultado

**Revisión necesaria antes de considerar la evidencia apta para difusión pública sin anonimización.** La integridad experimental es correcta; la confidencialidad no es perfecta.

| ZIP | Hallazgos | Clasificación |
|---|---|---|
| `r001.zip` | Dos manifests con CPU, sistema operativo, compilador, hashes y tokens de prueba; ningún nombre de usuario ni ruta personal detectados. | Bajo, metadatos técnicos esperados |
| `20261202T235229Z-97c41024e8ab4be8abc5526a8108b8fb.zip` | CPU, RAM, GPU, OS, perfil de energía, salida de D3D/OpenCL y mediciones; ningún nombre de usuario ni secreto detectados. | Bajo, huella técnica del equipo |
| `20261202T235328Z-2308f18080404e2e8ef3ed03b2ce08b1.zip` | Lo anterior más salida `vulkaninfo` con **deviceUUID, driverUUID y deviceLUID**. Estos valores pueden contribuir a identificar o correlacionar el mismo dispositivo entre registros. | Moderado, identificadores técnicos del dispositivo |
| `results-local.zip` | En `cpu.stdout.txt`, **12 apariciones de una ruta local bajo `C:\\Users\\[perfil]\\.ollama\\...`**, que expone el nombre de perfil del sistema. La misma información aparece en una **copia ZIP anidada** dentro del paquete. También contiene CPU, OS, estado energético y hashes. | Moderado, ruta de perfil local identificable |

No se observaron correos electrónicos, contraseñas, tokens de acceso, claves API ni direcciones MAC en la búsqueda realizada. Dos coincidencias de sintaxis tipo IPv4 en `vulkaninfo` corresponden al texto de versiones del driver, no a direcciones de red demostradas. Este resultado es una **inspección de las cuatro capturas recibidas**, no una garantía universal sobre secretos.

## Recomendación

1. **Mantener el original en una ubicación privada**, si necesitamos conservar su integridad exacta y la procedencia forense.
2. Publicar **derivaciones depuradas**, con un manifiesto separado que incluya el SHA-256 del paquete fuente, procedimiento de redacción, hash del paquete derivado y cambios aplicados. En la derivación de llama.cpp, sustituir las rutas de perfil por un marcador neutral tanto en el archivo normal como en el ZIP anidado. En Vulkan, redactar `deviceUUID`, `driverUUID` y `deviceLUID` si no son indispensables para un análisis.
3. Evitar colocar nuevas capturas sin inspección previa en `incoming/` del repositorio público. Revisar el recolector para normalizar/omitir esos campos por defecto.
4. **No confundir eliminar un archivo de la punta de la rama con eliminarlo de la historia de Git.** Como los originales ya fueron publicados, una eliminación convencional no revierte la exposición histórica. Cualquier saneamiento retroactivo requiere evaluar reescritura de historia, referencias, forks y caches; debe coordinarse por separado antes de alterar commits o afectar trazabilidad.

## Preservación

No se borraron ni sustituyeron los cuatro ZIP ni se reescribió historial durante esta auditoría. Ningún identificador personal de los paquetes se reproduce en este informe.

## Alcance técnico

Inspección de miembros ZIP, manifiestos JSON, stdout/stderr, patrones comunes de rutas, correos, IPv4, MAC y secretos; comprobación de presencia de UUID/LUID y ZIP anidado. Es posible que existan identificadores no reconocidos por patrones comunes.