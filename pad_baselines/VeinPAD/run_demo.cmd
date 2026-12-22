@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto install
if not exist "..\Tome2015\.venv\Scripts\python.exe" goto create
"..\Tome2015\.venv\Scripts\python.exe" -c "import cv2,numpy,scipy,sklearn,PIL,pytest,threadpoolctl;cv2.SIFT_create()" >nul 2>nul || goto create
set "PY=..\Tome2015\.venv\Scripts\python.exe"
goto start
:create
echo Setting up a local virtual environment for VeinPAD...
for %%V in (3.10 3.11 3.12) do (
    py -%%V -c "import sys" >nul 2>nul && (
        py -%%V -m venv .venv || goto failed
        goto install
    )
)
python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" || goto failed
python -m venv .venv || goto failed
:install
"%PY%" -m pip install --only-binary=:all: -q -r requirements.txt || goto failed
:start
set "RUN=runs\demo_%RANDOM%_%RANDOM%"
if /I "%~1"=="--all" goto all
"%PY%" -m vein_pad demo --out "%RUN%" || goto failed
"%PY%" -m pytest -q || goto failed
echo.
echo OK. Synthetic software check only. See %RUN%\out\summary.csv
if /I not "%~1"=="--no-pause" pause
exit /b 0
:all
"%PY%" -m examples.run_all --demo --fetch-bsif --out "%RUN%" || goto failed
echo OK. Synthetic software check only. See %RUN%\comparison.csv
if /I not "%~2"=="--no-pause" pause
exit /b 0
:failed
echo Please check the error above. See README.md for setup and usage.
if /I not "%~1"=="--no-pause" if /I not "%~2"=="--no-pause" pause
exit /b 1
