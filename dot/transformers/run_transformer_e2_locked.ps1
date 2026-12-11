$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$lock=[IO.File]::Open((Join-Path $PSScriptRoot "transformer_runs/transformer_runner.lock"),'OpenOrCreate','ReadWrite','None')
try {
    $py="C:/Users/user/AppData/Local/Programs/Python/Python310/python.exe"
    & $py -B run_transformer_e2.py locked
    if ($LASTEXITCODE) { throw "Locked E2 search failed: $LASTEXITCODE" }
} finally {
    $lock.Dispose()
}
