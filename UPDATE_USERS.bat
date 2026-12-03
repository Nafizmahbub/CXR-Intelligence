@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -B "scripts\update_users.py"
pause
