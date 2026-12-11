$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$lock=[IO.File]::Open((Join-Path $PSScriptRoot "transformer_runs/transformer_runner.lock"),'OpenOrCreate','ReadWrite','None')
try {
    & "C:/Users/user/AppData/Local/Programs/Python/Python310/python.exe" -B run_transformer_p127_half_dose.py
    if ($LASTEXITCODE) {throw "Mod-127 half-dose pilot failed: $LASTEXITCODE"}
} finally {
    $lock.Dispose()
}

