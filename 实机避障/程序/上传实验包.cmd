@echo off
setlocal
pushd "%~dp0"
if not exist "lab.sh" goto error
if not exist "lab_run.py" goto error
if not exist "gauge_reader.py" goto error
if not exist "field_vision.py" goto error
echo Target: SSH host lite3 - ~/lite3_lab
echo Upload only. Does not start motion or replace lab calibration.
ssh lite3 "mkdir -p ~/lite3_lab"
if errorlevel 1 goto error
scp .\lab.sh .\start_lite3_depth.sh .\lab_run.py .\lab_mission.py .\lab_setup.py .\lab_capture.py .\check_capture.py .\check_lab.py .\check_corridor.py .\walk_until_1m.py .\local_detour.py .\corridor_geometry.py .\depth_evidence.py .\ground_reference.py .\corridor_cloud.py .\horizon_distance.py .\depth_filter_5m.py .\lite3_ros.py .\gauge_reader.py .\field_vision.py lite3:lite3_lab/
if errorlevel 1 goto error
echo Upload complete. On the robot run: cd ~/lite3_lab
popd
pause
exit /b 0
:error
echo Upload incomplete. Check SSH and the program folder.
pause
exit /b 1
