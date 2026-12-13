# Local pipeline check for EXP-v0.3-01 on the RTX 4070 (1.5B): proxy -> harness -> stop proxy -> profile -> report.
param([string]$Model = "Qwen/Qwen2.5-1.5B-Instruct", [string]$Out = "x01_local", [int]$Port = 8014)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = (Resolve-Path ..\.venv\Scripts\python.exe).Path
if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
New-Item -ItemType Directory $Out | Out-Null
$p = Start-Process $py -ArgumentList '-m','kv_cartridge.proxy','--data-dir',"$Out/kvop",'--local-model',$Model,'--device','cuda',
    '--port',"$Port",'--consolidation-mode','manual','--promotion-mode','auto','--distiller-mode','keyword' `
    -RedirectStandardError "$Out/proxy.log" -RedirectStandardOutput "$Out/proxy.out" -NoNewWindow -PassThru
try {
    for ($i = 0; $i -lt 150; $i++) { try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/v1/models" -TimeoutSec 2).data.id -match 'cartridge') { break } } catch {}; Start-Sleep 2 }
    & $py benchmarks\exp_v03_layout.py run --base-url "http://127.0.0.1:$Port/v1" --data-dir "$Out/kvop" --tokenizer $Model --out $Out
} finally { Stop-Process -Id $p.Id -Force; Start-Sleep 3 }
& $py benchmarks\profile_ttft.py --data-dir "$Out/kvop" --scope domain:x01-k15 --model $Model --json "$Out/profile.json"
& $py benchmarks\exp_v03_layout.py report --out $Out --profile "$Out/profile.json"
