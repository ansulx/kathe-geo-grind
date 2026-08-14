# Run missing overnight steps (safe to run anytime — skips finished work).
Set-Location "c:\Users\HP\OneDrive\Desktop\kathe"
$env:USE_TF = "0"
$env:USE_TORCH = "1"
$env:PYTHONPATH = "c:\Users\HP\OneDrive\Desktop\kathe"
C:\kathe-venv\Scripts\python.exe -u scripts\run_post_kill_chain.py
