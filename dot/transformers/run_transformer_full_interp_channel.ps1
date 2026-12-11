$ErrorActionPreference='Stop'
$deadline=[DateTime]::UtcNow.AddMinutes(45)
do {
  try { $f=[IO.File]::Open((Resolve-Path 'transformer_runs/transformer_runner.lock'),'Open','ReadWrite','None'); break }
  catch [IO.IOException] { if([DateTime]::UtcNow -ge $deadline){throw}; Start-Sleep -Seconds 15 }
} while ($true)
try { & 'C:\Users\user\AppData\Local\Programs\Python\Python310\python.exe' -u -B transformer_full_interp_decoder_channel.py; $code=$LASTEXITCODE } finally { $f.Dispose() }
exit $code
