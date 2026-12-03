# Windows physical paired Qwen experiment

This package contains qwen_forward_pair.exe, qwen-physical-pair.ps1, LEP-SOURCE-COMMIT.txt and SHA256SUMS.txt, built on Windows CI from the PR HEAD. No weights are included. It verifies the local Ollama Q8_0 SHA256, runs five alternating scalar/AVX2 pairs on the six locked token IDs, preserves 60 samples and produces a unique ZIP. This is the same native C benchmark used by CI, with PowerShell-only orchestration.

From extracted package use PowerShell:

    $model = "$HOME\.ollama\models\blobs\sha256-31db9797248620627b127c47c75caa76ec2ce9b7de9dc0f2faca02ba59615818"
    powershell -NoProfile -ExecutionPolicy Bypass -File .\qwen-physical-pair.ps1 -Model $model

Output: results-local/qwen-paired/r002/<run-id>.zip. Physical timing on AL-LOW-END-01 is pending; do not claim this is a physical speedup until the ZIP is reviewed.
