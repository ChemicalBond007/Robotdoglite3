@echo off
chcp 65001 >nul
setlocal
pushd "%~dp0"
if "%~1"=="" (
    echo Drag one .l3cap recording onto this file.
    pause
    exit /b 2
)
if exist "runtime\python.exe" (
    "runtime\python.exe" -B "src\lab_capture.py" replay "%~f1" --csv "%~dpn1_%RANDOM%.csv"
) else (
    python -B "%~dp0..\实机避障\程序\lab_capture.py" replay "%~f1" --csv "%~dpn1_%RANDOM%.csv"
)
if errorlevel 1 goto error
echo Replay complete. CSV saved next to recording.
popd
pause
exit /b 0
:error
echo Replay failed. Check the recording and calibration.
pause
exit /b 1
