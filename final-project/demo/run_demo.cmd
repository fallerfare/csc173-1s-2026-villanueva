@echo off
setlocal
set "DEMO_PYTHON=%~dp0..\.venv-demo\Scripts\python.exe"
if not exist "%DEMO_PYTHON%" (
    echo Set up the demo environment first. See "%~dp0README.md".
    pause
    exit /b 1
)
"%DEMO_PYTHON%" "%~dp0webcam_demo.py" %*
if errorlevel 1 (
    pause
    exit /b 1
)
