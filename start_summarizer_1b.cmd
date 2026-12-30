@echo off
setlocal
cd /d "%~dp0"
if exist ".env" (
  for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
    if /i "%%A"=="LLAMA_SERVER_BIN" set "LLAMA_SERVER_BIN=%%B"
    if /i "%%A"=="LOCAL_MODEL_1B_PATH" set "LOCAL_MODEL_1B_PATH=%%B"
  )
)
if "%LLAMA_SERVER_BIN%"=="" set "LLAMA_SERVER_BIN=llama-server.exe"
if "%LOCAL_MODEL_1B_PATH%"=="" set "LOCAL_MODEL_1B_PATH=models\MiniCPM5-1B-cot-summary-UDQ8.gguf"
start "minicpm5-1b-summarizer" /b "%LLAMA_SERVER_BIN%" -m "%LOCAL_MODEL_1B_PATH%" --host 127.0.0.1 --port 8081 -ngl 99 -c 8192 -np 4 --jinja --cache-reuse 256 --alias minicpm5-1b-cot-summary > "%~dp0llama_summarizer.log" 2>&1
echo Started MiniCPM5-1B UDQ8 summarizer on http://127.0.0.1:8081 (log: %~dp0llama_summarizer.log)
