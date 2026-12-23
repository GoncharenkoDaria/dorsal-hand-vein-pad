@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "PYTHONPATH="
set "PY=.venv\Scripts\python.exe"
if /I "%~2"=="--verify-only" goto offline
if exist "%PY%" goto check
if not exist "..\Tome2015\.venv\Scripts\python.exe" goto create
"..\Tome2015\.venv\Scripts\python.exe" -c "import cv2,numpy,scipy,sklearn,PIL,pytest,threadpoolctl,certifi; cv2.SIFT_create()" >nul 2>nul || goto create
set "PY=..\Tome2015\.venv\Scripts\python.exe"
set "PYTHONPATH=%CD%\.local"
"%PY%" -c "import pywt" >nul 2>nul && goto start
"%PY%" -m pip install --only-binary=:all: --no-deps --target .local PyWavelets==1.8.0 || goto failed
goto start
:create
for %%V in (3.10 3.11 3.12) do (
    py -%%V -c "import sys" >nul 2>nul && (
        py -%%V -m venv .venv || goto failed
        goto check
    )
)
python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" || goto failed
python -m venv .venv || goto failed
:check
"%PY%" -c "import cv2,numpy,scipy,sklearn,PIL,pytest,threadpoolctl,certifi,pywt;cv2.SIFT_create()" >nul 2>nul && goto start
"%PY%" -m pip install --only-binary=:all: -r requirements.txt || goto failed
goto start
:offline
if exist "%PY%" goto verify
set "PY=..\Tome2015\.venv\Scripts\python.exe"
set "PYTHONPATH=%CD%\.local"
:verify
"%PY%" -m study --verify evidence || goto failed
"%PY%" -m pytest -q || goto failed
echo OK. Checked the saved experiment offline.
exit /b 0
:start
set "RUN=runs\demo_%RANDOM%_%RANDOM%"
set "FETCH="
if not exist "..\Tome2015\.cache\bsif.zip" set "FETCH=--fetch-bsif"
"%PY%" -m study --demo %FETCH% --out "%RUN%" || goto failed
"%PY%" -m pytest -q || goto failed
echo OK. Synthetic data only. See %RUN%\comparison.csv
if /I not "%~1"=="--no-pause" pause
exit /b 0
:failed
echo Please check the error above. See README.md for help.
if /I not "%~1"=="--no-pause" pause
exit /b 1
