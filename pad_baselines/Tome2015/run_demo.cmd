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
echo Creating a project-only Python environment...
for %%V in (3.10 3.11 3.12) do (
    py -%%V -c "import sys" >nul 2>nul && (
        py -%%V -m venv .venv || goto failed
        goto install
    )
)
python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" || goto failed
python -m venv .venv || goto failed
:install
"%PY%" -m pip install -q --only-binary=:all: -r requirements.txt || goto failed
"%PY%" -m tome_pad fetch all || goto failed
set "RUN=runs\demo_%RANDOM%_%RANDOM%"
"%PY%" -m tome_pad replay --out "%RUN%\contest.csv" || goto failed
"%PY%" -m tome_pad pairs --out "%RUN%\pairs.csv" || goto failed
"%PY%" -m tome_pad demo --out "%RUN%\synthetic" || goto failed
"%PY%" -m pytest -q || goto failed
echo.
echo OK. Results from synthetic software checks only.
echo See %RUN%\synthetic\out and %RUN%\contest.csv
echo The optional VERA test requires local documentation images.
if /i not "%~1"=="--no-pause" pause
exit /b 0
:failed
echo.
echo Check Python 3.10-3.12, network access and the error above. See README.md.
if /i not "%~1"=="--no-pause" pause
exit /b 1
