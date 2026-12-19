@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
cd /d "%~dp0"
python -B -u "实机避障\导出深度视频.py" %*
pause
