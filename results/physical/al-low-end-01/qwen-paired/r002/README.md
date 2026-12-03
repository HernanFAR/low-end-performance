# AL-LOW-END-01 — Physical Qwen scalar/AVX2 r002

Two independent physical runs were validated from the conversation upload, each containing 60 measurements (5 paired full Qwen sequences, 6 tokens, scalar and AVX2). The full study and original SHA-256 are recorded in [the physical report](../../../../../docs/research/physical-qwen-avx2-r002.md).

**Both unchanged original ZIPs have been uploaded to this directory and verified against the source bytes:**

| ZIP name | Exact SHA-256 |
|---|---|
| `20261203T040311Z-5ee415d9b4bb4649ba814277904f5e08.zip` | `5dda27dca992ae13a3165084b8a600f38eeff48fcd329524208aec6834685763` |
| `20261203T040545Z-5dbaf3459faa4e7b924fde3d4ce25244.zip` | `bba7208cdd918edbce83ed059482531f1942164e4818d25a4c9a7249c8690877` |

The two archives include manifest.json, samples.jsonl, summary.json and empty stderr.log. Their contents were inspected for common personal paths/secrets; only ordinary CPU, OS and power-plan metadata were observed. **Verified in GitHub on `evidence/append-only`:** first ZIP 2815 bytes, Git blob `97d29d8e4e08f41c9ec5143b9340e2f5bb68d469`; second ZIP 2820 bytes, Git blob `f0251469df1756dd943b5bbee7ab461b684f7334`. Both Git blobs match the exact original source files and SHA-256 recorded above. The binary preservation requirement is complete. Never overwrite either run.
