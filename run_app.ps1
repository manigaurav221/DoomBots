$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

if (Test-Path ".venv\Scripts\python.exe") {
    $PythonBin = ".\.venv\Scripts\python.exe"
} elseif (Test-Path ".venv\bin\python") {
    $PythonBin = ".venv/bin/python"
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $PythonBin = "python"
} else {
    Write-Error "Python not found. Create .venv and install requirements.txt first."
    exit 1
}

& $PythonBin -c "import streamlit" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Error "streamlit is not installed in '$PythonBin'. Run: $PythonBin -m pip install -r requirements.txt"
    exit 1
}

& $PythonBin -m streamlit run app.py @args
exit $LASTEXITCODE
