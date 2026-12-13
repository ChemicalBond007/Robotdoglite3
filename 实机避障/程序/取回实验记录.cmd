@echo off
setlocal
pushd "%~dp0"
set "OUT=lab_results_%RANDOM%_%RANDOM%"
if exist "%OUT%" goto error
mkdir "%OUT%"
if errorlevel 1 goto error
echo Copying task reports and camera recordings...
scp -r lite3:lite3_lab/runs "%OUT%"
if errorlevel 1 goto error
if not exist "%OUT%\runs\" goto error
echo Recordings copied to %OUT%\runs. Copying optional calibration next...
scp lite3:lite3_lab/lab_calibration.json lite3:lite3_lab/lab_body.json "%OUT%"
if errorlevel 1 echo Optional settings missing or incomplete. Keep any calibration files on the robot.
echo Saved to %OUT%
popd
pause
exit /b 0
:error
echo Incomplete copy. Keep the originals on the robot. Check SSH and the runs folder.
pause
exit /b 1
