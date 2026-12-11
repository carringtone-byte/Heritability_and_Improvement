$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$root=Join-Path $PSScriptRoot "transformer_runs"
$lock=[IO.File]::Open((Join-Path $root "transformer_runner.lock"),'OpenOrCreate','ReadWrite','None')
try {
    $py="C:\Users\user\AppData\Local\Programs\Python\Python310\python.exe"
    & $py -B calibrate_transformer_scale.py
    if ($LASTEXITCODE) { throw "Mod-61 development pilot failed: $LASTEXITCODE" }
} finally {
    $lock.Dispose()
}
