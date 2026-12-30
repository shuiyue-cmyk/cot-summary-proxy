@echo off
setlocal
cd /d "%~dp0"
if exist "%USERPROFILE%\.cargo\bin\cargo.exe" set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
cargo build --locked --release --manifest-path rust\Cargo.toml --target-dir rust\target
if errorlevel 1 exit /b 1
copy /y rust\target\release\cot-proxy.exe cot-proxy.exe >nul || exit /b 1
copy /y rust\target\release\cot-proxy-tui.exe cot-proxy-tui.exe >nul || exit /b 1
echo Built cot-proxy.exe and cot-proxy-tui.exe
exit /b 0
