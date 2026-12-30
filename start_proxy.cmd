@echo off
cd /d "%~dp0"
start "cot-summary-proxy" /b "%~dp0.venv\Scripts\python.exe" -m cot_proxy.app > "%~dp0proxy.log" 2>&1
echo Started cot-summary-proxy on http://127.0.0.1:18765 (log: %~dp0proxy.log)
