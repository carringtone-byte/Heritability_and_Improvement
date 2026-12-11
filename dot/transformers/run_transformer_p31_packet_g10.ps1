$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$guard = [IO.File]::Open((Join-Path $PSScriptRoot "transformer_runs/p31_packet_g10_runner.lock"), 'OpenOrCreate', 'ReadWrite', 'None')
try {
  $common = [IO.File]::Open((Join-Path $PSScriptRoot "transformer_runs/transformer_runner.lock"), 'OpenOrCreate', 'ReadWrite', 'None')
  try {
    & "C:/Users/user/AppData/Local/Programs/Python/Python310/python.exe" -B transformer_p31_packet_g10.py train
    if ($LASTEXITCODE) { throw "mod31 G10 failed: $LASTEXITCODE" }
  } finally { $common.Dispose() }
} finally { $guard.Dispose() }
