# LEPR V0003 — paquete físico Windows x64

El paquete contiene el benchmark **r003 V0002 AVX2 vs V0003 AVX2+F16C**, el perfil **r001 V0002** (control sin instrumentación), ambos scripts PowerShell, el origen del commit y hashes. Los modelos GGUF no se incluyen. Todos los ejecutables se generan en CI Windows/MSVC; compilar y verificar sintaxis no equivale a ejecutar el experimento físicamente.

Tras extraer el ZIP, en PowerShell:

```powershell
$model = "$HOME\.ollama\models\blobs\sha256-31db9797248620627b127c47c75caa76ec2ce9b7de9dc0f2faca02ba59615818"
powershell -NoProfile -ExecutionPolicy Bypass -File .\qwen-physical-pair-v3.ps1 -Model $model
powershell -NoProfile -ExecutionPolicy Bypass -File .\qwen-physical-profile.ps1 -Model $model
```

Cada script verifica el SHA256 del modelo existente y genera un ZIP nuevo de evidencia bajo `results-local/`, sin sobrescribir runs previos. No modifica drivers, BIOS, configuraciones ni runtimes instalados. El benchmark r003 debe mantener identidad completa de logits; perfil r001 contrasta overhead y atribuye tiempo por etapa/capa.

**Observación:** aún no se ha ejecutado físicamente V0003 en AL-LOW-END-01. Las cifras CI no son sustitutas. La variabilidad entre runners en el perfil F16 y Q8 hace necesario el nuevo perfil físico antes de elegir una segunda especialización. No subir pesos de modelo ni rutas personales a la rama pública.

**Handoff:** cuando el usuario ejecute ambos scripts, revisar primero summaries, samples, layers, hashes y condiciones de frecuencia/temperatura no registradas. Archivar ZIP bajo `evidence/append-only` sólo después de auditoría de privacidad y confirmación de integridad.
