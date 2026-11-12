# GPU part of the project on the PC (RTX 5080): FinBERT and the LLM.
#
# Start it by double-clicking start_pc.cmd in the unpacked pc_bundle folder.
# It works on an empty Windows 11 PC; only the NVIDIA driver must be installed.
#
# What it installs (and uninstall_pc.cmd removes again):
#   - Python 3.13 for the current user (winget), if it is not there yet
#   - Ollama (winget), if it is not there yet, and the model qwen3.5:9b (about 6 GB)
#   - all Python packages into .venv inside this folder (PyTorch with CUDA, about 3 GB)
#   - the FinBERT model into .hf_cache inside this folder
# Everything it installed outside this folder is listed in installed_by_script.txt.
# The classification saves its progress: if the script is interrupted, start it again.

param([string]$Model = "qwen3.5:9b")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$State = Join-Path $PSScriptRoot "installed_by_script.txt"
$env:PIP_NO_CACHE_DIR = "1"                               # no pip cache in the user profile
$env:HF_HOME = Join-Path $PSScriptRoot ".hf_cache"         # FinBERT stays inside this folder
$env:PYTHONUTF8 = "1"

function Run($exe, [string[]]$argList) {
    & $exe @argList
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $exe $($argList -join ' ')" }
}
function Note($what) {
    if (-not ((Test-Path $State) -and (Get-Content $State) -contains $what)) { Add-Content -Path $State -Value $what }
}
function Winget($id) {
    Run winget @("install", "--id", $id, "-e", "--silent", "--accept-package-agreements", "--accept-source-agreements")
}
function OllamaUp {
    try { Invoke-RestMethod -Uri "http://localhost:11434/api/version" -TimeoutSec 3 | Out-Null; return $true } catch { return $false }
}

Write-Host "== Checks"
if (-not (Test-Path "data\interim\events.parquet")) { throw "data missing: unpack the whole pc_bundle.zip and start from that folder" }
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw "NVIDIA driver missing: install it from nvidia.com, then start again" }
if (-not (Get-Command winget -ErrorAction SilentlyContinue)) { throw "winget missing: install 'App Installer' from the Microsoft Store, then start again" }
& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

Write-Host "== Python"
$Python = Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"
if (-not (Test-Path $Python)) {
    Run winget @("install", "--id", "Python.Python.3.13", "-e", "--scope", "user", "--silent",
                 "--accept-package-agreements", "--accept-source-agreements")
    Note "python"
}
if (-not (Test-Path $Python)) { throw "Python not found at $Python after the installation" }

Write-Host "== Ollama"
$Ollama = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
if (-not (Test-Path $Ollama)) {
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmd) { $Ollama = $cmd.Source } else { Winget "Ollama.Ollama"; Note "ollama" }
}
if (-not (Test-Path $Ollama)) { throw "Ollama not found at $Ollama after the installation" }
if (-not (OllamaUp)) {
    Start-Process -FilePath $Ollama -ArgumentList "serve" -WindowStyle Hidden
    for ($i = 0; $i -lt 30 -and -not (OllamaUp); $i++) { Start-Sleep -Seconds 1 }
    if (-not (OllamaUp)) { throw "Ollama server does not start" }
}
$had = (& $Ollama list) -match [regex]::Escape($Model)
Run $Ollama @("pull", $Model)
if (-not $had) { Note "model:$Model" }

Write-Host "== Python packages into .venv (PyTorch with CUDA 12.8 for the RTX 50xx)"
if (-not (Test-Path ".venv\Scripts\python.exe")) { Run $Python @("-m", "venv", ".venv") }
$py = ".venv\Scripts\python.exe"
Run $py @("-m", "pip", "install", "--upgrade", "pip")
# Exit code 0 only if a CUDA build of PyTorch is installed (written so that it prints nothing to stderr).
& $py -c "import sys, importlib.util as u; sys.exit(1 if u.find_spec('torch') is None else 0 if __import__('torch').cuda.is_available() else 1)"
if ($LASTEXITCODE -ne 0) {
    Run $py @("-m", "pip", "install", "--force-reinstall", "torch", "--index-url", "https://download.pytorch.org/whl/cu128")
}
Run $py @("-m", "pip", "install", "-r", "requirements.txt")
Run $py @("-c", "import torch; assert torch.cuda.is_available(), 'PyTorch sees no GPU'; print('GPU:', torch.cuda.get_device_name(0))")

Write-Host "== 1/3 PhraseBank test of all methods, including the LLM"
Run $py @("analysis\05_eval_phrasebank.py", "--llm", $Model)

Write-Host "== 2/3 Classifying all headlines (FinBERT, LLM zero-shot, LLM few-shot)"
Run $py @("analysis\06_classify.py", "--methods", "vader", "lm", "nb", "finbert", "llm-zero", "llm-few", "--model", $Model)

Write-Host "== 3/3 Backtest"
Run $py @("analysis\07_backtest.py")
Run $py @("transfer.py", "results")

Write-Host ""
Write-Host "== Done. Copy results_from_pc.zip to the notebook."
Write-Host "   To remove everything this script installed: double-click uninstall_pc.cmd"
