@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
echo Optional first-time setup for this PC. Requires 64-bit Python 3.11 and Internet access.
echo This installs the packages in requirements.txt. It does not run any experiment.
set "VENV=%LOCALAPPDATA%\AEV_Sensitivity_13\venv"
if exist "%VENV%\Scripts\python.exe" goto install
if defined AEV_PYTHON goto custom_python
where py >nul 2>nul || goto path_python
py -3.11 -c "import struct; assert struct.calcsize('P') == 8" >nul 2>nul || goto path_python
py -3.11 -m venv "%VENV%" || goto failed
goto install
:path_python
where python >nul 2>nul || goto missing
python -c "import sys,struct; assert sys.version_info[:2] == (3,11) and struct.calcsize('P') == 8" >nul 2>nul || goto missing
python -m venv "%VENV%" || goto failed
goto install
:custom_python
"%AEV_PYTHON%" -c "import sys,struct; assert sys.version_info[:2] == (3,11) and struct.calcsize('P') == 8" >nul 2>nul || goto missing
"%AEV_PYTHON%" -m venv "%VENV%" || goto failed
:install
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r "%~dp0requirements.txt" || goto failed
echo Environment ready. If your Gurobi license is configured on this PC, double-click start.cmd.
pause
exit /b 0
:missing
echo Could not locate a 64-bit Python 3.11 installation. Install it or set AEV_PYTHON to its python.exe.
pause
exit /b 1
:failed
echo Setup did not finish. Review the message above. No experiment was started.
pause
exit /b 1
