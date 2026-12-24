@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto packages
where uv >nul 2>nul
if errorlevel 1 goto python
uv python install 3.12
if errorlevel 1 goto python
uv run --no-project --python 3.12 python -m venv .venv
if exist "%PY%" goto packages
:python
py -3.12 -m venv .venv
if errorlevel 1 py -3.11 -m venv .venv
if not exist "%PY%" python -m venv .venv
if not exist "%PY%" goto error
:packages
"%PY%" -c "import sys,tkinter; assert (3,11) <= sys.version_info[:2] <= (3,12), 'Install 64-bit Python 3.12 with Tcl/Tk'"
if errorlevel 1 goto error
"%PY%" -m ensurepip --upgrade
if errorlevel 1 goto error
"%PY%" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 goto error
"%PY%" fetch_assets.py
if errorlevel 1 goto error
echo Checking MediaPipe with a blank frame. The webcam stays off during setup.
"%PY%" -c "from frankanstain.vision import Tracker; import numpy as np; detector=Tracker('assets/hand_landmarker.task'); detector.process(np.zeros((480,640,3),dtype=np.uint8),1.0); detector.close()"
if errorlevel 1 goto error
"%PY%" -m unittest discover -s tests -q
if errorlevel 1 goto error
"%PY%" -m frankanstain --backend mujoco --verify
if errorlevel 1 goto error
echo Setup complete. Open run.cmd to start the simulator.
if "%~1"=="" pause
exit /b 0
:error
echo Setup incomplete. Check your internet connection and 64-bit Python 3.12 installation.
echo Rerun setup.cmd to resume. No robot is connected.
if "%~1"=="" pause
exit /b 1
