param(
 [Parameter(Mandatory=$true)][string]$Model,
 [string]$Exe="",
 [string]$OutputRoot=""
)
$ErrorActionPreference="Stop"
$lockedModel="31db9797248620627b127c47c75caa76ec2ce9b7de9dc0f2faca02ba59615818"
if(!$Exe){$Exe=Join-Path $PSScriptRoot "qwen_forward_pair_v3.exe"}
if(!(Test-Path -LiteralPath $Exe)){throw "qwen_forward_pair_v3.exe missing: $Exe"}
if(!(Test-Path -LiteralPath $Model)){throw "GGUF model missing: $Model"}
$Exe=(Resolve-Path -LiteralPath $Exe).Path
$Model=(Resolve-Path -LiteralPath $Model).Path
$actual=(Get-FileHash -LiteralPath $Model -Algorithm SHA256).Hash.ToLowerInvariant()
if($actual -ne $lockedModel){throw "Unexpected GGUF bytes"}
if(!$OutputRoot){$OutputRoot=Join-Path $PSScriptRoot "results-local"}
$run=[DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ")+"-"+[guid]::NewGuid().ToString("N")
$out=Join-Path $OutputRoot "qwen-paired/r003/$run"
New-Item -Path $out -ItemType Directory -ErrorAction Stop | Out-Null
$commitFile=Join-Path (Split-Path -Parent $Exe) "LEP-SOURCE-COMMIT.txt"
$commit=if(Test-Path -LiteralPath $commitFile){(Get-Content -LiteralPath $commitFile -Raw).Trim()}else{"unverified-local-build"}
$manifest=[ordered]@{
 schema="lep.qwen-physical-paired.v2"
 run_id=$run
 source_commit=$commit
 model_sha256=$actual
 executable_sha256=(Get-FileHash -LiteralPath $Exe -Algorithm SHA256).Hash
 platform="Windows physical computer"
 variants=@("V0002-avx2","V0003-avx2-f16c")
 prompt_token_ids=@(151644,872,198,9707,0,151645)
 context=128
 threads=1
 pairs=5
 warmup_pairs=1
 order="AB,BA,AB,BA,AB"
 cpu=(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors)
 os=(Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber)
 power=(powercfg /getactivescheme | Out-String)
 physical_reference=$true
}
$summary=[ordered]@{schema="lep.qwen-paired-summary.v2";run_id=$run;status="incomplete";bitwise_logits_equal=$false}
try{
 $stdout=Join-Path $out "samples.jsonl"
 $stderr=Join-Path $out "stderr.log"
 $arguments='"'+$Model.Replace('"','\"')+'"'
 Write-Host "Measuring AVX2 V0002 vs F16C V0003 against verified Q8_0 GGUF..."
 $opts=@{FilePath=$Exe;ArgumentList=$arguments;PassThru=$true;Wait=$true;NoNewWindow=$true;RedirectStandardOutput=$stdout;RedirectStandardError=$stderr}
 $process=Start-Process @opts
 $summary.exit_code=$process.ExitCode
 $records=@(Get-Content -LiteralPath $stdout | Where-Object {$_ -ne ""} | ForEach-Object {$_ | ConvertFrom-Json})
 $summary.samples_count=$records.Count
 if($process.ExitCode -ne 0){throw "Native benchmark exit $($process.ExitCode)"}
 if($records.Count -ne 60){throw "Expected 60 samples"}
 $pairs=@()
 for($p=0;$p -lt 5;$p++){
  $baseline=@($records | Where-Object {$_.pair -eq $p -and $_.mode -eq "avx2"} | Sort-Object position)
  $candidate=@($records | Where-Object {$_.pair -eq $p -and $_.mode -eq "avx2_f16c"} | Sort-Object position)
  if($baseline.Count -ne 6 -or $candidate.Count -ne 6){throw "Incomplete pair $p"}
  for($i=0;$i -lt 6;$i++){
   if($baseline[$i].position -ne $i -or $candidate[$i].position -ne $i -or $baseline[$i].token -ne $candidate[$i].token -or $baseline[$i].logits_fnv64 -ne $candidate[$i].logits_fnv64 -or $baseline[$i].checksum -ne $candidate[$i].checksum){throw "Logit divergence pair $p token $i"}
  }
  $s=($baseline | Measure-Object -Property seconds -Sum).Sum
  $a=($candidate | Measure-Object -Property seconds -Sum).Sum
  if($s -le 0 -or $a -le 0){throw "Invalid timing"}
  $pairs+=@{pair=$p;avx2_seconds=$s;avx2_f16c_seconds=$a;speedup=$s/$a;candidate_faster=($a -lt $s)}
 }
 $sorted=@($pairs | ForEach-Object {$_.speedup} | Sort-Object)
 $favorable=@($pairs | Where-Object {$_.candidate_faster}).Count
 $summary.bitwise_logits_equal=$true
 $summary.pairs=$pairs
 $summary.favorable_pairs=$favorable
 $summary.median_paired_speedup=$sorted[2]
 $summary.accepted=($favorable -ge 4 -and $sorted[2] -ge 1.05)
 $summary.status=if($summary.accepted){"completed"}else{"measured-not-accepted"}
 Write-Host "Median paired speedup: $($summary.median_paired_speedup)x; $favorable/5 favorable"
}catch{
 $summary.error=$_.Exception.Message
 Write-Warning $summary.error
}finally{
 if(Test-Path -LiteralPath (Join-Path $out "samples.jsonl")){$summary.samples_sha256=(Get-FileHash -LiteralPath (Join-Path $out "samples.jsonl") -Algorithm SHA256).Hash.ToLowerInvariant()}
 $manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $out "manifest.json") -Encoding UTF8
 $summary | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $out "summary.json") -Encoding UTF8
 $zip="$out.zip"
 Compress-Archive -Path (Join-Path $out "*") -DestinationPath $zip
 Write-Host "Evidence ZIP: $zip"
}
