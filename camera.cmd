@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto install
".venv\Scripts\python.exe" -c "import mujoco, cv2, mediapipe" >nul 2>nul
if errorlevel 1 goto install
".venv\Scripts\python.exe" fetch_assets.py --offline
if not errorlevel 1 goto camera
:install
echo Preparing the camera and MuJoCo on this computer...
call setup.cmd auto
if errorlevel 1 goto failed
:camera
call run.cmd --backend mujoco --mode camera %*
exit /b %errorlevel%
:failed
".venv\Scripts\python.exe" -c "import cv2, mediapipe" >nul 2>nul
if errorlevel 1 goto unavailable
".venv\Scripts\python.exe" fetch_assets.py --offline --only hand
if errorlevel 1 goto unavailable
echo Full setup is incomplete. Trying webcam control with kinematics only.
call run.cmd --mode camera --backend kinematic %*
exit /b %errorlevel%
:unavailable
echo Setup did not finish. You can still try run.cmd --backend kinematic
pause
exit /b 1
