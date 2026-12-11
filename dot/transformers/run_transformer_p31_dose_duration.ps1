$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$lock = [IO.File]::Open((Join-Path $PSScriptRoot "transformer_runs/p31_dose_duration_runner.lock"), 'OpenOrCreate', 'ReadWrite', 'None')
try {
  $common = [IO.File]::Open((Join-Path $PSScriptRoot "transformer_runs/transformer_runner.lock"), 'OpenOrCreate', 'ReadWrite', 'None')
  try {
    & "C:/Users/user/AppData/Local/Programs/Python/Python310/python.exe" -B transformer_p31_dose_duration.py train
    if ($LASTEXITCODE) { throw "mod31 dose-duration training failed: $LASTEXITCODE" }
  } finally { $common.Dispose() }
} finally { $lock.Dispose() }
