@echo off
setlocal enabledelayedexpansion

echo ======================================================
echo   Easy Stem Separator - AMD GPU Setup (ROCm)
echo   Optimized for AMD Radeon RX 7900 XTX
echo ======================================================
echo.

REM ---- Check Python ----
py --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo         Install Python 3.12 from https://www.python.org/downloads/
    pause
    exit /b 1
)

for /f "tokens=2 delims= " %%v in ('py --version 2^>^&1') do set PYVER=%%v
echo [OK] Found Python %PYVER%

REM ---- Check for existing venv ----
if exist "venv" (
    echo [INFO] Virtual environment already exists. Reusing it.
) else (
    echo [1/5] Creating virtual environment...
    py -m venv venv
)
call venv\Scripts\activate.bat

echo.
echo [2/5] Installing AMD ROCm SDK for Windows...
echo        (This enables GPU acceleration on your 7900 XTX)
echo.
pip install --no-cache-dir ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm-7.2.1.tar.gz

if errorlevel 1 (
    echo.
    echo [WARN] ROCm SDK install had issues. Trying alternative approach...
    echo        If GPU doesn't work, the app will fall back to CPU.
)

echo.
echo [3/5] Installing ROCm-enabled PyTorch (GPU-accelerated AI engine)...
echo.
pip install --no-cache-dir ^
    "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1%%2Brocm7.2.1-cp312-cp312-win_amd64.whl" ^
    "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchaudio-2.9.1%%2Brocm7.2.1-cp312-cp312-win_amd64.whl" ^
    "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchvision-0.24.1%%2Brocm7.2.1-cp312-cp312-win_amd64.whl"

if errorlevel 1 (
    echo.
    echo [WARN] ROCm PyTorch install failed. Installing CPU PyTorch as fallback...
    pip install torch torchaudio torchvision
)

echo.
echo [4/5] Installing stem separation AI and dependencies...
echo.
pip install demucs "gradio>=4.0" soundfile librosa pydub numpy scipy audioread torchcodec

echo.
echo [5/5] Verifying GPU setup...
echo.
py -c "import torch; gpu=torch.cuda.is_available(); name=torch.cuda.get_device_name(0) if gpu else 'None'; print(f'GPU Available: {gpu}'); print(f'GPU Name: {name}')"

echo.
echo ======================================================
echo   Setup complete!
echo.
echo   IMPORTANT - AMD Driver Requirement:
echo     Make sure you have AMD Adrenalin driver 26.2.2+
echo     Download: https://www.amd.com/en/support
echo.
echo   To run the app:
echo     Double-click "run.bat"
echo   Or manually:
echo     venv\Scripts\activate
echo     py app.py
echo ======================================================
pause
