$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$lock = [IO.File]::Open((Join-Path $PSScriptRoot "transformer_runs/transformer_runner.lock"), 'OpenOrCreate', 'ReadWrite', 'None')
try {
  & "C:/Users/user/AppData/Local/Programs/Python/Python310/python.exe" -B transformer_sixhour_e3.py train
  if ($LASTEXITCODE) { throw "E3 capped experiment failed: $LASTEXITCODE" }
} finally {
  $lock.Dispose()
}
