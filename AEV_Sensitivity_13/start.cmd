@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONPATH="
set "RUNPY="
if defined AEV_PYTHON goto explicit
set "CANDIDATE=%LOCALAPPDATA%\AEV_Sensitivity_13\venv\Scripts\python.exe"
call :probe
if defined RUNPY goto ready
for /f "delims=" %%P in ('where python.exe 2^>nul ^| findstr /i /v "WindowsApps"') do (
    set "CANDIDATE=%%P"
    call :probe
    if defined RUNPY goto ready
)
for %%B in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3" "%USERPROFILE%\.conda") do (
    set "CANDIDATE=%%~B\python.exe"
    call :probe
    if defined RUNPY goto ready
    for /d %%D in ("%%~B\envs\*") do (
        set "CANDIDATE=%%~fD\python.exe"
        call :probe
        if defined RUNPY goto ready
    )
)
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*" "%ProgramFiles%\Python3*") do (
    set "CANDIDATE=%%~fD\python.exe"
    call :probe
    if defined RUNPY goto ready
)
for /f "tokens=1,*" %%A in ('py -0p 2^>nul') do (
    for /f "tokens=* delims=* " %%C in ("%%B") do (
        set "CANDIDATE=%%C"
        call :probe
        if defined RUNPY goto ready
    )
)
echo No compatible 64-bit Python environment found. Use setup_env.cmd with Python 3.11,
echo or set AEV_PYTHON to an existing python.exe with all packages in requirements.txt.
goto failed

:explicit
set "CANDIDATE=%AEV_PYTHON%"
call :probe
if defined RUNPY goto ready
echo AEV_PYTHON must point to a working 64-bit python.exe 3.10+ with all required packages.
echo Review requirements.txt or clear AEV_PYTHON to enable automatic selection.
goto failed

:probe
if not exist "%CANDIDATE%" exit /b 1
"%CANDIDATE%" -B -c "import sys,importlib.util as u; sys.exit(0 if sys.version_info >= (3,10) and sys.maxsize > 2**32 and all(u.find_spec(n) for n in ('numpy','gurobipy','pandas','openpyxl')) else 1)" >nul 2>nul
if errorlevel 1 exit /b 1
set "RUNPY=%CANDIDATE%"
exit /b 0

:ready
"%RUNPY%" -B -X utf8 -u "%~dp0run_all.py" %*
set "RC=%ERRORLEVEL%"
if "%RC%"=="0" goto finish
echo Please review the messages above or the logs under results\_launcher.
goto finish

:failed
set "RC=1"
:finish
if "%~1"=="" pause
exit /b %RC%
