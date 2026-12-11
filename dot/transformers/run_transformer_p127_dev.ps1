$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$lock=[IO.File]::Open((Join-Path $PSScriptRoot "transformer_runs/transformer_runner.lock"),'OpenOrCreate','ReadWrite','None')
try {
    & "C:/Users/user/AppData/Local/Programs/Python/Python310/python.exe" -B calibrate_transformer_p127.py
    if ($LASTEXITCODE) { throw "Mod-127 development pilot failed: $LASTEXITCODE" }
} finally {
    $lock.Dispose()
}
