@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python environment missing. Check the .venv folder.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run "app.py"
if errorlevel 1 pause
