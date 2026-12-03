param([string]$LlamaBench="", [string]$Model="", [string]$Build="build", [switch]$SkipLlama)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$run = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ") + "-" + [guid]::NewGuid().ToString("N")
$out = Join-Path $root "results-local/physical-lab/r001/$run"
New-Item -ItemType Directory -Path $out | Out-Null
$bin = Join-Path $root "$Build/bin"
$manifest = [ordered]@{schema="lep.physical-lab.v1";run_id=$run;platform="AL-LOW-END-01";commit=(git rev-parse HEAD);dirty=[bool](git status --porcelain);cpu=(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors);ram=(Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,Speed,ConfiguredClockSpeed,DataWidth);gpu=(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion);os=(Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber);power=(powercfg /getactivescheme | Out-String);binaries=@{};steps=@{}}
function Invoke-Probe($name,$exe,$arguments) {
 if (!(Test-Path $exe)) {$manifest.steps[$name]="missing executable";return}
 $manifest.binaries[$name]=(Get-FileHash $exe -Algorithm SHA256).Hash
 Write-Host "Running $name..."
 # Native stderr is diagnostic output, not a PowerShell terminating error.
 # Start-Process redirects native streams directly to files.
 try {
  $quoted = @($arguments | ForEach-Object { '"' + ([string]$_).Replace('"','\"') + '"' })
  $opts = @{FilePath=$exe;Wait=$true;PassThru=$true;NoNewWindow=$true;RedirectStandardOutput="$out/$name.txt";RedirectStandardError="$out/$name.stderr.txt"}
  if($quoted.Count -gt 0){$opts.ArgumentList=$quoted}
  $process = Start-Process @opts
  $manifest.steps[$name]=$process.ExitCode
 } catch {
  $manifest.steps[$name]="launch failed: $($_.Exception.Message)"
  Write-Warning "$name could not be executed: $($_.Exception.Message)"
 }
}
try {
 Invoke-Probe "cpu" "$bin/lep_physical_cpu.exe" @()
 Invoke-Probe "graphics" "$bin/lep_physical_gpu.exe" @()
 Invoke-Probe "q8" "$bin/q8_dot_compare.exe" @()
 $vk=Get-Command vulkaninfo.exe -ErrorAction SilentlyContinue
 if($vk){Invoke-Probe "vulkan" $vk.Source @()}else{$manifest.steps["vulkan"]="vulkaninfo not installed"}
 if(!$SkipLlama -and $LlamaBench -and $Model){
  $hash=(Get-FileHash $Model -Algorithm SHA256).Hash.ToLower()
  if($hash -ne "31db9797248620627b127c47c75caa76ec2ce9b7de9dc0f2faca02ba59615818"){throw "Unexpected model hash"}
  $manifest.model_sha256=$hash
  Invoke-Probe "llama-version" $LlamaBench @("--version")
  Invoke-Probe "llama-cpu" $LlamaBench @("-m",$Model,"-p","128,512","-n","128","-t","1,2,4,8","-ngl","0","-r","3","-b","512","-ub","128","-ctk","f16","-ctv","f16","-fa","off","--repack","1","-o","json")
 }else{$manifest.steps["llama-cpu"]="not requested"}
}finally{
 $manifest | ConvertTo-Json -Depth 8 | Set-Content "$out/manifest.json" -Encoding UTF8
 $zip="$out.zip"; Compress-Archive -Path "$out/*" -DestinationPath $zip
 Write-Host "Evidence: $zip"
}
