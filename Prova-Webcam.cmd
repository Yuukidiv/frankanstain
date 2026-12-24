@echo off
setlocal
cd /d "%~dp0"
echo Mostra un palmo fermo a 50 cm. Quando leggi Pronto, tieni premuto Spazio e muovi la mano.
echo Per 15 secondi registro solo tempi e stati in runs. Nessuna immagine viene salvata.
call run.cmd --backend mujoco --diagnose %*
exit /b %errorlevel%
