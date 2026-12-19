@echo off
setlocal
pushd "%~dp0"
if not exist "lab.sh" goto error
if not exist "lab_run.py" goto error
if not exist "gauge_reader.py" goto error
if not exist "field_vision.py" goto error
if not exist "hand_motion.py" goto error
if not exist "check_hand.py" goto error
echo Target: SSH host lite3 - ~/lite3_lab
echo Upload only. Does not start motion or replace lab calibration.
ssh lite3 "mkdir -p ~/lite3_lab"
if errorlevel 1 goto error
scp .\box_measure.py .\check_capture.py .\check_corridor.py .\check_cruise.py .\check_hand.py .\check_lab.py .\check_rgb_direct.py .\check_rgb_hand.py .\check_stop20.py .\cone_detour.py .\corridor_cloud.py .\corridor_geometry.py .\cruise_feedback.py .\cruise_probe.py .\depth_evidence.py .\depth_fast.py .\depth_filter_5m.py .\depth_kernels.c .\depth_once.py .\direct.sh .\field_vision.py .\floor_measure.py .\gauge_live.py .\gauge_once.py .\gauge_reader.py .\ground_reference.py .\hand_motion.py .\horizon_distance.py .\lab.sh .\lab_capture.py .\lab_mission.py .\lab_run.py .\lab_setup.py .\lite3_ros.py .\local_detour.py .\motion_time.py .\preview_cone.py .\preview_gaps.py .\rgb.sh .\rgb_camera.py .\rgb_direct.py .\rgb_hand.py .\rgb_posture.py .\start_lite3_depth.sh .\stop20.py .\triangle_detour.py .\walk_until_1m.py lite3:lite3_lab/
if errorlevel 1 goto error
echo Upload complete. On the robot run: cd ~/lite3_lab
popd
pause
exit /b 0
:error
echo Upload incomplete. Check SSH and the program folder.
pause
exit /b 1
