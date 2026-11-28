@echo off
title Easy Stem Separator

REM ---- AMD ROCm Environment Variables ----
REM These prevent GPU memory issues on the 7900 XTX
set PYTORCH_NO_HIP_MEMORY_CACHING=1
set HIP_VISIBLE_DEVICES=0
set HSA_OVERRIDE_GFX_VERSION=11.0.0

REM ---- Activate virtual environment ----
call venv\Scripts\activate.bat

echo.
echo ======================================
echo   Starting Easy Stem Separator...
echo   Your browser will open automatically
echo ======================================
echo.

set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
python app.py

pause
