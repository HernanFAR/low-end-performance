# r004 — correction of quantizer block serialization

Supersedes r003 execution while preserving r003 and failed evidence. CI 46915582735 failed the explicit signed-code contract on all native toolchains; upstream CI 46915583090 rejected 1024/1024 blocks before timing. Both were caused by writing quantized codes at b[i] instead of b[i+2], overwriting the scale and leaving the last two bytes uninitialized. Correct the offset only; independently test every output byte. Align upstream buffers to avoid violating ggml block alignment. Keep workload, domain, tolerance, and timings from r003. The implementation of v0001/v0002 is not changed. No measurements from the failed run are promoted.

Evidence path ggml-reference/r002 or llama-reference/r002. New run IDs. The CMake source dir and source file are versioned here; r003 remains recoverable via its immutable revision.
