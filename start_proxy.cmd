@echo off
setlocal
cd /d "%~dp0"
if not exist "cot-proxy.exe" goto build
if exist "cot-proxy-tui.exe" goto run
:build
call build_native.cmd
if errorlevel 1 exit /b 1
:run
"%~dp0cot-proxy-tui.exe" --start-proxy
