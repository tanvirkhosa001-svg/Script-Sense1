@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title ScriptSense

if not exist "%~dp0venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at "%~dp0venv".
    pause
    exit /b 1
)

set "PORT=5000"
for %%P in (5000 5001 5002 5003 5004 5005) do (
    netstat -ano | findstr ":%%P " | findstr "LISTENING" >nul 2>&1
    if errorlevel 1 (
        set "PORT=%%P"
        goto :found_port
    )
)

:found_port
set "SCRIPTSENSE_PORT=%PORT%"
echo.
echo  =============================================
echo   ScriptSense is starting on:
echo   http://127.0.0.1:%PORT%
echo  =============================================
echo  Your browser will open automatically.
echo  Keep this window open while using ScriptSense.
echo  Close this window (or press Ctrl+C) to stop.
echo.

start "" /b cmd /c "timeout /t 4 /nobreak >nul & start "" http://127.0.0.1:%PORT%"
"%~dp0venv\Scripts\python.exe" -B "%~dp0app.py"

if errorlevel 1 (
    echo.
    echo [ERROR] ScriptSense stopped with an error.
    pause
)
