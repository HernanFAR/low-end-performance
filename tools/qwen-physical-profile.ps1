param(
 [Parameter(Mandatory=$true)][string]$Model,
 [string]$Exe="",
 [string]$OutputRoot=""
)
$ErrorActionPreference="Stop"
$digest="31db9797248620627b127c47c75caa76ec2ce9b7de9dc0f2faca02ba59615818"
if(!$Exe){$Exe=Join-Path $PSScriptRoot "qwen_forward_profile.exe"}
if(!(Test-Path -LiteralPath $Exe)){throw "qwen_forward_profile.exe missing"}
if(!(Test-Path -LiteralPath $Model)){throw "GGUF not found"}
$Exe=(Resolve-Path -LiteralPath $Exe).Path
$Model=(Resolve-Path -LiteralPath $Model).Path
$actual=(Get-FileHash -LiteralPath $Model -Algorithm SHA256).Hash.ToLowerInvariant()
if($actual -ne $digest){throw "Unexpected model SHA-256"}
if(!$OutputRoot){$OutputRoot=Join-Path $PSScriptRoot "results-local"}
$rid=[DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ")+"-"+[guid]::NewGuid().ToString("N")
$out=Join-Path $OutputRoot "qwen-profile/r001/$rid"
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
$commitFile=Join-Path (Split-Path -Parent $Exe) "LEP-SOURCE-COMMIT.txt"
$commit=if(Test-Path $commitFile){(Get-Content $commitFile -Raw).Trim()}else{"unverified-local-build"}
$stages=@("embedding","attention_norm","attn_q","attn_k","attn_v","qk_norms","rope","kv_append","gqa","attn_output","attn_residual","ffn_norm","ffn_gate","ffn_up","swiglu","ffn_down","ffn_residual","final_norm","lm_head")
$manifest=[ordered]@{
 schema="lep.qwen-physical-profile-run.v1"
 run_id=$rid
 source_commit=$commit
 model_sha256=$actual
 executable_sha256=(Get-FileHash $Exe -Algorithm SHA256).Hash.ToLowerInvariant()
 platform="Windows physical computer"
 cpu=(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors)
 os=(Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber)
 power=(powercfg /getactivescheme | Out-String)
 token_ids=@(151644,872,198,9707,0,151645)
 backend="V0002 AVX2"
 context=128
 threads=1
 pairs=5
 warmup_pairs=1
 stages=$stages
 reference="same-binary instrumented versus uninstrumented"
 physical_reference=$true
}
$summary=[ordered]@{schema="lep.qwen-physical-profile-summary.v1";run_id=$rid;status="incomplete"}
try{
 $raw=Join-Path $out "capture.jsonl"
 $stderr=Join-Path $out "stderr.log"
 $argument='"'+$Model.Replace('"','\"')+'"'
 $opts=@{FilePath=$Exe;ArgumentList=$argument;PassThru=$true;Wait=$true;NoNewWindow=$true;RedirectStandardOutput=$raw;RedirectStandardError=$stderr}
 Write-Host "Profiling full Qwen AVX2 with 5 AB/BA pairs..."
 $process=Start-Process @opts
 $summary.exit_code=$process.ExitCode
 if($process.ExitCode -ne 0){throw "Native profiler exit $($process.ExitCode)"}
 $sampleLines=New-Object 'System.Collections.Generic.List[string]'
 $layerLines=New-Object 'System.Collections.Generic.List[string]'
 $samples=@();$layers=@()
 foreach($line in [System.IO.File]::ReadAllLines($raw)){
   if(!$line.Trim()){continue}
   $item=$line | ConvertFrom-Json
   if($item.kind -eq "sample"){$samples+=@($item);$sampleLines.Add($line)}
   elseif($item.kind -eq "layer"){$layers+=@($item);$layerLines.Add($line)}
   else{throw "Unknown profiler row"}
 }
 if($samples.Count -ne 60 -or $layers.Count -ne 140){throw "Incomplete capture"}
 $utf8=[System.Text.UTF8Encoding]::new($false)
 [System.IO.File]::WriteAllLines((Join-Path $out "samples.jsonl"),$sampleLines.ToArray(),$utf8)
 [System.IO.File]::WriteAllLines((Join-Path $out "layers.jsonl"),$layerLines.ToArray(),$utf8)
 $pairs=@()
 $totals=[double[]]::new($stages.Count)
 for($p=0;$p -lt 5;$p++){
   $plain=@($samples | Where-Object {$_.pair -eq $p -and $_.mode -eq "plain"} | Sort-Object position)
   $profiled=@($samples | Where-Object {$_.pair -eq $p -and $_.mode -eq "profiled"} | Sort-Object position)
   if($plain.Count -ne 6 -or $profiled.Count -ne 6){throw "Incomplete pair $p"}
   for($i=0;$i -lt 6;$i++){
      if($plain[$i].position -ne $i -or $profiled[$i].position -ne $i -or
         $plain[$i].token -ne $profiled[$i].token -or
         $plain[$i].logits_fnv64 -ne $profiled[$i].logits_fnv64 -or
         $plain[$i].checksum -ne $profiled[$i].checksum){throw "Logits differ $p/$i"}
      if($profiled[$i].stages.Count -ne $stages.Count){throw "Stage counts mismatch"}
      for($j=0;$j -lt $stages.Count;$j++){$totals[$j]+=[double]$profiled[$i].stages[$j]}
   }
   $s=($plain | Measure-Object -Property seconds -Sum).Sum
   $t=($profiled | Measure-Object -Property seconds -Sum).Sum
   if($s -le 0 -or $t -le 0){throw "Invalid timing"}
   $pairs+=@{pair=$p;plain_seconds=$s;profiled_seconds=$t;overhead_ratio=$t/$s}
 }
 $sorted=@($pairs | ForEach-Object {$_.overhead_ratio} | Sort-Object)
 $wall=($pairs | Measure-Object -Property profiled_seconds -Sum).Sum
 $rank=@(for($j=0;$j -lt $stages.Count;$j++){@{stage=$stages[$j];seconds=$totals[$j];share_of_profiled_wall=$totals[$j]/$wall}})
 $rank=@($rank | Sort-Object seconds -Descending)
 $summary.pairs=$pairs
 $summary.median_overhead_ratio=$sorted[2]
 $summary.overhead_gate_pass=($sorted[2] -le 1.05)
 $summary.logits_equal=$true
 $summary.total_profiled_wall_seconds=$wall
 $summary.stage_ranking=$rank
 $summary.status=if($summary.overhead_gate_pass){"completed"}else{"exploratory-high-overhead"}
 Write-Host "Profiling complete; overhead median=$($summary.median_overhead_ratio); attn_v share may vary by hardware"
}catch{
 $summary.error=$_.Exception.Message
 Write-Warning $summary.error
}finally{
 foreach($name in @("capture.jsonl","samples.jsonl","layers.jsonl")){
   $file=Join-Path $out $name
   if(Test-Path $file){$summary[$name.Replace(".","_")+"_sha256"]=(Get-FileHash $file -Algorithm SHA256).Hash.ToLowerInvariant()}
 }
 $manifest | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $out "manifest.json") -Encoding UTF8
 $summary | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $out "summary.json") -Encoding UTF8
 Compress-Archive -Path (Join-Path $out "*") -DestinationPath "$out.zip"
 Write-Host "Evidence ZIP: $out.zip"
}
