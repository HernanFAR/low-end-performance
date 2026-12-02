# Low-End Performance

Laboratorio de inferencia especializada en C, con AL-LOW-END-01 (Whiskey Lake / UHD 620) como referencia física y Qwen3-0.6B Q8_0 como primer modelo.

- [Programa acumulativo](docs/execution/accumulative-program.md)
- [Checkpoint](docs/execution/checkpoint.md)
- [Matemática y oportunidades de Qwen](docs/research/qwen3-0.6b.md)
- [Protocolo inicial de benchmark Q8](benchmarks/q8-dot/r001/README.md)
- [Revisiones de referencia](references/lock.json)

## Primer corte: benchmark de dot Q8_0

Requiere CMake >= 3.20, compilador C17 y Python 3.10+ para captura de evidencia (no participa en el cálculo).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
python3 tools/run_benchmark.py --build build --variant v0001
```

En Windows utilizar `py -3` si `python3` no está en PATH. La captura genera un directorio único debajo de results/, sin sustituir registros previos. El runner requiere un árbol Git limpio para atribuir correctamente el código; usar --allow-dirty sólo para ensayos explícitamente no comparables.

El benchmark inicial usa datos sintéticos, no infiere Qwen completo. No mide la UHD 620 ni demuestra mejora sobre GGML. No requiere descargar pesos. Las variantes experimentales se conservan por revisión e identidad, sin sobrescribir resultados.
