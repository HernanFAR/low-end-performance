# AL-LOW-END-01 — inventario físico r001

Fecha 2026-12-02. Procedencia: diagnóstico PowerShell entregado por el propietario y capturas CPU-Z en la misma conversación. Se excluyen nombres de usuario, rutas privadas, seriales y logs originales. El inventario no certifica rendimiento.

| Propiedad | Observación |
|---|---|
| CPU | Intel Core i5-8265U, Whiskey Lake-U, 4c/8t, C0 |
| ISA | AVX2, FMA3; F16C previsto por microarquitectura, comprobar por CPUID |
| Caché | L1D/L1I 32 KiB/core 8-way; L2 256 KiB/core 4-way; L3 6 MiB 12-way |
| GPU | Intel UHD Graphics 620 / GT2, driver 27.20.100.9749 |
| RAM | 16 GiB, dos módulos single-rank de 8 GiB, dual-channel confirmado |
| Memoria | 1197 MHz DRAM observados (~2394 MT/s), 17-17-17-39, tRFC420, CR2T |
| Almacenamiento | Crucial MX500 1 TB SATA, Healthy |
| SO | Windows 11 Pro x64, build 26200 |
| Energía | Performance |
| Ollama | 0.40.19, Vulkan detecta iGPU pero la excluye por defecto |
| Git | 2.42.0 |
| RAM libre al diagnóstico | 2.38 GiB, Qwen3.5-2B cargado |

Techo DDR4 aritmético de 38.4 GB/s a 2400 MT/s y dos canales; Intel declara hasta 37.5 GB/s para esta CPU. Ninguno representa ancho de banda sostenido medido. El baseline histórico Q8 de 28.41 t/s no fue controlado. Para medir: CPU/iGPU por separado, contadores cuando sea posible, concurrencia, frecuencia, temperatura, working set, fase de prefill y decode.

Referencia anterior: the-alive-lab/foundation/infrastructure/reference-platforms/low-end.md. Este documento no modifica aquella superficie organizacional.
