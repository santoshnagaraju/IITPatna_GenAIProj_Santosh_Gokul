# One-click start for the demo:  right-click > Run with PowerShell,  or  .\start.ps1
Set-Location $PSScriptRoot
$ollama = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
if (Test-Path $ollama) {
    if (-not (Get-Process ollama -ErrorAction SilentlyContinue)) { Start-Process $ollama -ArgumentList "serve" -WindowStyle Hidden; Start-Sleep 3 }
}
# Models are cached after the first run; offline mode skips slow Hugging Face update checks.
if (Test-Path "$env:USERPROFILE\.cache\huggingface\hub\models--cross-encoder--ms-marco-MiniLM-L-6-v2") { $env:HF_HUB_OFFLINE = "1" }
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
.\.venv\Scripts\python -m streamlit run app.py
