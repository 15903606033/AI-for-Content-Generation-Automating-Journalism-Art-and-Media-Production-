@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0.."
set "ROOT=%CD%"
if not exist logs mkdir logs
if not exist cache\tmp mkdir cache\tmp
set "LOG=%ROOT%\logs\01_setup.txt"
REM ---- keep every cache inside the project folder ----
set "PIP_CACHE_DIR=%ROOT%\cache\pip"
set "HF_HOME=%ROOT%\hf_cache"
set "TORCH_HOME=%ROOT%\cache\torch"
set "TMP=%ROOT%\cache\tmp"
set "TEMP=%ROOT%\cache\tmp"
echo [START] %date% %time% > "%LOG%"
echo [1/5] Collecting GPU / system information ...
echo ===== nvidia-smi ===== >> "%LOG%"
nvidia-smi >> "%LOG%" 2>&1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv >> "%LOG%" 2>&1
echo ===== python launchers ===== >> "%LOG%"
where python >> "%LOG%" 2>&1
where py >> "%LOG%" 2>&1
py -0p >> "%LOG%" 2>&1
powershell -NoProfile -Command "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | Format-List; (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB; Get-PSDrive C | Select-Object Used,Free | Format-List" >> "%LOG%" 2>&1
REM ---- choose a Python interpreter (3.12 > 3.11 > 3.10 > 3.13 > default) ----
set "PYEXE="
for %%V in (3.12 3.11 3.10 3.13) do (
  if not defined PYEXE (
    py -%%V -c "import sys" >nul 2>&1 && set "PYEXE=py -%%V"
  )
)
if not defined PYEXE (
  python -c "import sys" >nul 2>&1 && set "PYEXE=python"
)
echo PYEXE=!PYEXE! >> "%LOG%"
if not defined PYEXE (
  echo [ERROR] No Python found >> "%LOG%"
  echo [ERROR] No Python interpreter found. Please tell Claude.
  pause
  exit /b 1
)
echo [2/5] Creating isolated virtual environment in project folder (.venv) ...
if not exist .venv\Scripts\python.exe (
  !PYEXE! -m venv .venv >> "%LOG%" 2>&1
)
set "VPY=%ROOT%\.venv\Scripts\python.exe"
"%VPY%" --version >> "%LOG%" 2>&1
"%VPY%" -m pip install --upgrade pip >> "%LOG%" 2>&1
REM ---- CUDA wheel channel: cu128 for RTX 50-series (Blackwell), cu126 otherwise ----
set "CU=cu126"
nvidia-smi --query-gpu=name --format=csv,noheader > cache\gpuname.txt 2>nul
findstr /C:"RTX 50" cache\gpuname.txt >nul && set "CU=cu128"
echo CU=!CU! >> "%LOG%"
echo [3/5] Installing PyTorch (CUDA !CU!) - large download, please wait ...
"%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/!CU! >> "%LOG%" 2>&1
echo [4/5] Installing research libraries ...
"%VPY%" -m pip install -r requirements.txt >> "%LOG%" 2>&1
"%VPY%" -m pip freeze > "%ROOT%\logs\pip_freeze.txt" 2>&1
echo [5/5] GPU smoke test ...
"%VPY%" code\smoke_env.py >> "%LOG%" 2>&1
echo [END] %date% %time% >> "%LOG%"
echo.
echo SETUP FINISHED. Starting the experiment worker in this window (close the window to stop it) ...
"%VPY%" -u code\worker.py
pause
