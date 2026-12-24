@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call setup.cmd auto
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m frankanstain %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo Please check the error above. Run setup.cmd for full support.
pause
exit /b 1
