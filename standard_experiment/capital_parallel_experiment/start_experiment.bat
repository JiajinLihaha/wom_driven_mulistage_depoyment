@echo off
setlocal
set "PYTHON_EXE=C:\Users\RESEARCHER\anaconda3\envs\myenv3-gurobi13-python311\python.exe"
if not exist "%PYTHON_EXE%" (
  echo Project Python was not found. Open run_experiment.py in your project IDE.
  pause
  exit /b 1
)
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
"%PYTHON_EXE%" -u -B "%~dp0run_experiment.py" %*
set "RUN_EXIT_CODE=%ERRORLEVEL%"
echo.
echo Experiment launcher exit code: %RUN_EXIT_CODE%
pause
exit /b %RUN_EXIT_CODE%
