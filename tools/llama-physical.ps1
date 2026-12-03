param(
 [Parameter(Mandatory=$true)][string]$Model,
 [string]$Exe="",
 [string]$OutputRoot="",
 [int[]]$Threads=@(1,2,4,8)
)
$ErrorActionPreference="Stop"
$locked="31db9797248620627b127c47c75caa76ec2ce9b7de9dc0f2faca02ba59615818"
$upstream="52f6e0247a5a7b0aecaa8e70ac128f6942899c4c"
if (!$Exe) {$Exe=Join-Path $PSScriptRoot "llama-bench.exe"}
if (!(Test-Path -LiteralPath $Exe)) { throw "llama-bench executable missing: $Exe" }
if (!(Test-Path -LiteralPath $Model)) { throw "GGUF missing: $Model" }
$Exe=(Resolve-Path -LiteralPath $Exe).Path
$Model=(Resolve-Path -LiteralPath $Model).Path
if ((Get-FileHash -LiteralPath $Model -Algorithm SHA256).Hash.ToLowerInvariant() -ne $locked) { throw "Model SHA256 mismatch: must use pinned Q8_0 bytes" }
$commitFile=Join-Path (Split-Path $Exe -Parent) "UPSTREAM-COMMIT.txt"
if (!(Test-Path -LiteralPath $commitFile) -or (Get-Content $commitFile -Raw).Trim() -ne $upstream) { throw "Benchmark build identity missing or mismatched" }
if (!$OutputRoot) {$OutputRoot=Join-Path $PSScriptRoot "results-local"}
$run=[DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ")+"-"+[guid]::NewGuid().ToString("N")
$out=Join-Path $OutputRoot "llama-physical/r001/$run"
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
$manifest=[ordered]@{
 schema="lep.llama-physical.v1";run_id=$run;upstream_commit=$upstream;gguf_sha256=$locked;
 exe_sha256=(Get-FileHash -LiteralPath $Exe -Algorithm SHA256).Hash;
 threads=$Threads;prompt_tokens=@(128,512);generated_tokens=128;repetitions=3;
 batch=512;ubatch=128;gpu_layers=0;kv="f16";flash_attention="off";repack=1;
 cpu=(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors);
 os=(Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber);
 power=(powercfg /getactivescheme | Out-String);physical_reference=$true;steps=@{};
}
function RunNative([string]$name,[string[]]$arguments){
 $stdout=Join-Path $out "$name.stdout.txt";$stderr=Join-Path $out "$name.stderr.txt"
 # Start-Process captures stderr separately, preventing native command warnings from aborting PowerShell.
 $encoded=@($arguments|ForEach-Object {'"'+($_.Replace('"','\"'))+'"'})
 $options=@{FilePath=$Exe;Wait=$true;PassThru=$true;NoNewWindow=$true;RedirectStandardOutput=$stdout;RedirectStandardError=$stderr}
 if($encoded.Count){$options.ArgumentList=$encoded}
 $process=Start-Process @options
 $manifest.steps[$name]=$process.ExitCode
 if($process.ExitCode -ne 0){Write-Warning "$name returned code $($process.ExitCode)"}
}
try {
 RunNative "version" @("--version")
 $threadsArg=($Threads -join ",")
 RunNative "cpu" @("-m",$Model,"-p","128,512","-n","128","-t",$threadsArg,"-ngl","0","-r","3","-b","512","-ub","128","-ctk","f16","-ctv","f16","-fa","off","--repack","1","-o","json")
} finally {
 $manifest | ConvertTo-Json -Depth 7 | Set-Content (Join-Path $out "manifest.json") -Encoding utf8
 $zip="$out.zip";Compress-Archive -Path (Join-Path $out "*") -DestinationPath $zip -ErrorAction Stop
 Write-Host "Evidence ZIP: $zip"
}
