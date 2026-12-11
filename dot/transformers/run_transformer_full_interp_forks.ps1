$ErrorActionPreference='Stop'
$f=[IO.File]::Open((Resolve-Path 'transformer_runs/transformer_runner.lock'),'Open','ReadWrite','None')
try { & 'C:\Users\user\AppData\Local\Programs\Python\Python310\python.exe' -u -B transformer_full_interp_decoder_forks.py; $code=$LASTEXITCODE } finally { $f.Dispose() }
exit $code
