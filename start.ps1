# One-click start for the demo:  .\start.ps1   (or right-click > Run with PowerShell)
Set-Location $PSScriptRoot
$ollama = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
if ((Test-Path $ollama) -and -not (Get-Process ollama -ErrorAction SilentlyContinue)) {
    Start-Process $ollama -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep 3
}
.\.venv\Scripts\python -m streamlit run app.py
