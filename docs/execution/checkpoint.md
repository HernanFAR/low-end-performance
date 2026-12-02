# Checkpoint — corte inicial

Fecha: 2026-12-02. Base main: 3decec723937602244da975dbc2483cd4d90aa23. Rama research/benchmark-foundations. No merge autorizado por rutina.

Se consultaron programa acumulativo, investigación Qwen, inventario Alive Lab y procedimientos de Development (operations/BOOTSTRAP-code-development-and-verification.md y ci-cost-policy.md). No se localizó un procedimiento independiente bajo el nombre exacto autonomous-execution; se aplica el flujo operacional encontrado y el mandato del usuario.

| ID | Estado | Evidencia / siguiente acción |
|---|---|---|
| A01 | verified documental | docs/research/platforms/al-low-end-01-r001.md; sin medición nueva |
| A02 | active | referencias de tags resueltas, hashes declarados; falta verificar bytes y revisión vendorizada de Ollama |
| A03/A04 | active | C17/CMake y CI preparados; verificar jobs reales |
| A05/A09 | active | benchmark-first r001 y runner append-only; falta verificar ejecución y durabilidad |
| B01/B02 | active | binary16 y dot escalar; cuantizador y diferencial GGML pendientes |
| resto | ready según dependencias / no iniciado | consultar grafo |

Primera unidad: protocolo q8-dot/r001, v0001 escalar, fixtures, oráculo independiente, matriz CI y pruebas de colisión. No afirmar CI verde hasta comprobar HEAD y conclusión. No introducir variante optimizada hasta conservar baseline ejecutado. La prueba inicial es sintética y no certifica inferencia completa.

Siguiente acción: abrir PR, inspeccionar CI, archivar evidencia de baseline sin sobrescribir, luego A06 (GGUF) y diferencial GGML. Probar descarga con SHA y explorar instrumentación en ramas independientes cuando estén habilitadas.
