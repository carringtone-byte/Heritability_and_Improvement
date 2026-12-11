$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$lock=[IO.File]::Open((Join-Path $PSScriptRoot "transformer_runs/transformer_runner.lock"),'OpenOrCreate','ReadWrite','None')
try {
    & "C:/Users/user/AppData/Local/Programs/Python/Python310/python.exe" -B run_transformer_p127_founder_low_wd.py
    if ($LASTEXITCODE) {throw "Mod-127 founder-only pilot failed: $LASTEXITCODE"}
} finally {
    $lock.Dispose()
}
