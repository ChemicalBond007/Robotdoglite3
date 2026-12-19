@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist "%~dp0runtime\python.exe" (
    set "TCL_LIBRARY=runtime/tcl/tcl8.6"
    set "TK_LIBRARY=runtime/tcl/tk8.6"
    "%~dp0runtime\python.exe" -B -u "%~dp0src\gesture_link.py"
) else (
    python -B -u "%~dp0src\gesture_link.py"
)
pause
