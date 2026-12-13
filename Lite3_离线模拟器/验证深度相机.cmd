@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0"
set "PY=python"
if exist "runtime\python.exe" set "PY=runtime\python.exe"
if "%~1"=="" (
    "%PY%" -B -X utf8 "src\camera_trials.py" --prompt
) else (
    "%PY%" -B -X utf8 "src\camera_trials.py" --prompt "%~f1"
)
set "RC=%errorlevel%"
popd
if not "%RC%"=="0" echo Check the recording, measured configuration and output folder.
pause
exit /b %RC%
