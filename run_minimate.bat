@echo off
setlocal EnableExtensions
chcp 65001 >nul
title MINIMATE Joint v3 - ONNX INT8 Offline CPU

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

set "PYTHON_EXE="
if exist "%ROOT%\.venv\Scripts\python.exe" set "PYTHON_EXE=%ROOT%\.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "%ROOT%\.venv_voice\Scripts\python.exe" set "PYTHON_EXE=%ROOT%\.venv_voice\Scripts\python.exe"
if not defined PYTHON_EXE if exist "%ROOT%\..\minimate\.venv_voice\Scripts\python.exe" set "PYTHON_EXE=%ROOT%\..\minimate\.venv_voice\Scripts\python.exe"

if not defined PYTHON_EXE (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [LOI] Khong tim thay Python 3.10+. Hay cai Python truoc roi chay lai.
        pause
        exit /b 1
    )
    echo [LAN DAU] Dang tao moi truong .venv va cai thu vien ONNX nhe...
    python -m venv "%ROOT%\.venv"
    if errorlevel 1 (
        echo [LOI] Khong tao duoc .venv.
        pause
        exit /b 1
    )
    "%ROOT%\.venv\Scripts\python.exe" -m pip install -r "%ROOT%\requirements.txt"
    if errorlevel 1 (
        echo [LOI] Cai dat requirements.txt that bai.
        pause
        exit /b 1
    )
    set "PYTHON_EXE=%ROOT%\.venv\Scripts\python.exe"
)

set "PYTHONPATH=%ROOT%\src"
set "PYTHONUTF8=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "USE_TF=0"

echo ============================================================
echo   MINIMATE Joint v3 - Zipformer + ONNX INT8 + Piper TTS
echo   Python : %PYTHON_EXE%
echo   URL    : http://127.0.0.1:8765
echo   Nhan Ctrl+C hoac dong cua so nay de tat ung dung.
echo ============================================================
echo.

"%PYTHON_EXE%" -m minimate.monitor_server --root "%ROOT%" --port 8765 --tts piper --open-browser %*
if errorlevel 1 (
    echo.
    echo [LOI] Ung dung dung dot ngot. Kiem tra thong bao phia tren ^(vi du: cong 8765 dang ban^).
    pause
    exit /b 1
)
endlocal
