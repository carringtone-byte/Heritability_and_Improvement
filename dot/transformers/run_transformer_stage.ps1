param([ValidateSet("gate","dev","locked")][string]$Stage="gate",[ValidateSet("v1","v2")][string]$Version="v1",[string]$Tag="",[string]$PacketWeight="",[string]$WarmFraction="")
$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$root = Join-Path $PSScriptRoot "transformer_runs"
New-Item -Force -ItemType Directory -Path $root | Out-Null
$lockPath = Join-Path $root "transformer_runner.lock"
$lock = [IO.File]::Open($lockPath,'OpenOrCreate','ReadWrite','None')
try {
  $py="C:\Users\user\AppData\Local\Programs\Python\Python310\python.exe"
  if ($Stage -eq "gate") { $params = @("run_transformer_gate.py","--version",$Version) }
  else { $params = @("transformer_e1.py",$Stage,"--gate",$Version); if ($Tag) {$params += @("--tag",$Tag)}; if ($PacketWeight) {$params += @("--packet-weight",$PacketWeight)}; if ($WarmFraction) {$params += @("--warm-fraction",$WarmFraction)} }
  Write-Output "$(Get-Date -Format o) starting $Stage"
  & $py -B @params
  if ($LASTEXITCODE) { throw "Transformer $Stage failed: $LASTEXITCODE" }
  Write-Output "$(Get-Date -Format o) completed $Stage"
} finally {
  $lock.Dispose()
}
