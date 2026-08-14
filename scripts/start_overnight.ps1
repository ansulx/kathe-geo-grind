# Overnight GPU chain — run once, leave PC awake.
# Monitor: Get-Content runs\POST_KILL_CHAIN.log -Wait -Tail 5 -Encoding UTF8
# Stop:    New-Item runs\STOP_CHAIN -ItemType File

$ErrorActionPreference = "Stop"
Set-Location "c:\Users\HP\OneDrive\Desktop\kathe"

$env:USE_TF = "0"
$env:USE_TORCH = "1"
$env:PYTHONPATH = "c:\Users\HP\OneDrive\Desktop\kathe"
$env:TOKENIZERS_PARALLELISM = "false"
$env:PYTHONUNBUFFERED = "1"

$py = "C:\kathe-venv\Scripts\python.exe"
$chain = "scripts\run_post_kill_chain.py"

# Already running?
$existing = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -like "*run_post_kill_chain*" }
if ($existing) {
    Write-Host "[overnight] Already running PID(s): $($existing.ProcessId -join ', ')"
    exit 0
}

# Preflight
if (-not (Test-Path $py)) { throw "Missing venv: $py" }
if (-not (Test-Path "data\processed\hf\en_ks_ultrashort")) { throw "Missing ultrashort dataset" }
if (-not (Test-Path "data\processed\hf\en_ks_short_gold")) { throw "Missing short_gold dataset" }

if (Test-Path "runs\STOP_CHAIN") { Remove-Item "runs\STOP_CHAIN" -Force }
if (Test-Path "runs\POST_KILL_CHAIN_DONE") { Remove-Item "runs\POST_KILL_CHAIN_DONE" -Force }

Write-Host "[overnight] Starting post-kill chain at $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
& $py -u $chain
