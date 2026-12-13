@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0runtime\python.exe" (
    set "TCL_LIBRARY=runtime/tcl/tcl8.6"
    set "TK_LIBRARY=runtime/tcl/tk8.6"
    "%~dp0runtime\python.exe" -B "%~dp0src\sim_app.py"
) else (
    python -B "%~dp0src\sim_app.py"
)
if errorlevel 1 pause
