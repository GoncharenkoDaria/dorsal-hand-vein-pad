@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "OMP_NUM_THREADS=2"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=2"
set "PY=.venv\Scripts\python.exe"
if /I "%~1"=="--verify-only" goto verify
set "PYTHONPATH="
if exist "%PY%" goto install
for %%V in (3.10 3.11 3.12) do (
    py -%%V -c "import sys" >nul 2>nul && (
        py -%%V -m venv .venv || goto failed
        goto install
    )
)
python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" || goto failed
python -m venv .venv || goto failed
:install
"%PY%" -c "import torch, pywt, cv2, pytest, sklearn; assert torch.__version__.split('+')[0] == '2.8.0'" >nul 2>nul && goto run
"%PY%" -m pip install --only-binary=:all: -r requirements.txt || goto failed
:run
"%PY%" -m asaari verify evidence --baseline ..\PADStudy\evidence || goto failed
"%PY%" -m pytest -q || goto failed
set "OUT=runs\demo_%RANDOM%_%RANDOM%"
"%PY%" -m asaari run --demo --out "%OUT%" || goto failed
echo OK. Synthetic data only. See %OUT%\results\comparison.csv
if /I not "%~1"=="--no-pause" pause
exit /b 0
:verify
if not exist "%PY%" set "PY=python"
"%PY%" -m asaari verify evidence --baseline ..\PADStudy\evidence || exit /b 1
exit /b 0
:failed
echo Please see README.md and the error message above.
if /I not "%~1"=="--no-pause" pause
exit /b 1
