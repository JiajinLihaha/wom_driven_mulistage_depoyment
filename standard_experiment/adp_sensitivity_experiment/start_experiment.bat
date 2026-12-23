@echo off
setlocal
cd /d "%~dp0\..\.."
"C:\Users\RESEARCHER\anaconda3\envs\myenv3-gurobi13-python311\python.exe" -u -B "standard_experiment\adp_sensitivity_experiment\run_experiment.py"
set "experiment_exit_code=%ERRORLEVEL%"
echo.
echo Experiment exited with code %experiment_exit_code%.
pause
exit /b %experiment_exit_code%
