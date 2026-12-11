$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$root=Join-Path $PSScriptRoot "transformer_runs"
$lock=[IO.File]::Open((Join-Path $root "transformer_runner.lock"),'OpenOrCreate','ReadWrite','None')
try {
    $py="C:\Users\user\AppData\Local\Programs\Python\Python310\python.exe"
    & $py -B correct_transformer_mod31_hard.py
    if ($LASTEXITCODE) { throw 'Hard control correction did not finish' }
} finally {
    $lock.Dispose()
}
