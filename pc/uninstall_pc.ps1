# Removes what run_on_pc.ps1 installed. Start it by double-clicking uninstall_pc.cmd.
#
# Removes only what installed_by_script.txt lists as installed by the script
# (Python, Ollama with all its models, or only the model if Ollama was there before),
# plus .venv and .hf_cache in this folder. Delete the folder yourself afterwards,
# after copying results_from_pc.zip to the notebook.

Set-Location $PSScriptRoot
$State = Join-Path $PSScriptRoot "installed_by_script.txt"
$installed = @()
if (Test-Path $State) { $installed = @(Get-Content $State) }

Write-Host "This removes:"
if ($installed -contains "ollama") { Write-Host "  - Ollama and all its models (folder $env:USERPROFILE\.ollama)" }
foreach ($m in ($installed | Where-Object { $_ -like "model:*" })) { Write-Host "  - Ollama model $($m.Substring(6))" }
if ($installed -contains "python") { Write-Host "  - Python 3.13" }
Write-Host "  - .venv and .hf_cache in $PSScriptRoot"
$answer = Read-Host "Continue? (y/n)"
if ($answer -ne "y") { Write-Host "Nothing removed."; exit 0 }

$ollama = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
if ($installed -contains "ollama") {
    Get-Process -Name "ollama", "ollama app" -ErrorAction SilentlyContinue | Stop-Process -Force
    winget uninstall --id Ollama.Ollama -e --silent
    Remove-Item -Recurse -Force (Join-Path $env:USERPROFILE ".ollama") -ErrorAction SilentlyContinue
} else {
    foreach ($m in ($installed | Where-Object { $_ -like "model:*" })) {
        if (Test-Path $ollama) { & $ollama rm $m.Substring(6) } else { & ollama rm $m.Substring(6) }
    }
}

# Leave the .venv before removing it, and free the Python files.
Get-Process -Name "python" -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -like "$PSScriptRoot*" } | Stop-Process -Force
Remove-Item -Recurse -Force ".venv", ".hf_cache" -ErrorAction SilentlyContinue

if ($installed -contains "python") {
    winget uninstall --id Python.Python.3.13 -e --silent
    winget uninstall --id Python.Launcher -e --silent 2>$null
}

Remove-Item $State -ErrorAction SilentlyContinue
Write-Host ""
Write-Host "Done. You can now delete the folder $PSScriptRoot."
