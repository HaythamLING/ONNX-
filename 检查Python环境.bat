@echo off
setlocal EnableExtensions
chcp 65001 >nul
title Stream Enhancer - Python Check
set "PYTHONUTF8=1"

rem Work from the folder containing server.py, whether this BAT is in the
rem project root or inside the server folder.
cd /d "%~dp0"
if exist "server.py" goto :found
if exist "server\server.py" (
  cd /d "server"
  goto :found
)
echo [WARN] server.py not found; checking Python only.
echo.

:found
echo.
echo ===== Stream Enhancer Python check =====
echo Project: "%CD%"
echo.

echo [Python launcher]
where py >nul 2>nul
if errorlevel 1 echo   py launcher: NOT FOUND
if not errorlevel 1 py -0p
echo.

echo [Default python]
where python >nul 2>nul
if errorlevel 1 echo   python: NOT FOUND
if not errorlevel 1 python --version
if not errorlevel 1 python -c "import sys, platform; print('  path   :', sys.executable); print('  arch   :', platform.architecture()[0])"
echo.

echo [Compatible Python 3.10-3.12]
for %%V in (3.12 3.11 3.10) do (
  py -%%V --version >nul 2>nul
  if errorlevel 1 echo   %%V: not found
  if not errorlevel 1 py -%%V --version
)
echo.

echo [Default python compatibility]
python -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>nul
if errorlevel 1 echo   [WARN] default python is not 3.10-3.12
if not errorlevel 1 echo   [OK] default python is 3.10-3.12
python -c "import platform; raise SystemExit(0 if platform.architecture()[0] == '64bit' else 1)" >nul 2>nul
if errorlevel 1 echo   [WARN] default python is not 64-bit
if not errorlevel 1 echo   [OK] default python is 64-bit
echo.

echo [Virtual environment]
if not exist ".venv\Scripts\python.exe" goto :no_venv
echo   .venv found
".venv\Scripts\python.exe" --version
".venv\Scripts\python.exe" -c "import sys, platform; print('  path   :', sys.executable); print('  arch   :', platform.architecture()[0])"
".venv\Scripts\python.exe" -m pip --version >nul 2>nul
if errorlevel 1 echo   [WARN] pip missing or broken
if not errorlevel 1 ".venv\Scripts\python.exe" -m pip --version
".venv\Scripts\python.exe" -c "import numpy, cv2, websockets, onnxruntime; print('  deps   : OK')" >nul 2>nul
if errorlevel 1 echo   [WARN] dependencies missing or broken
if not errorlevel 1 echo   deps: OK
goto :after_venv
:no_venv
echo   .venv not found; run 启动服务.bat to create it
:after_venv
echo.

echo [Project files]
if exist "server.py" echo   server.py: OK
if not exist "server.py" echo   server.py: NOT FOUND
if exist "requirements.txt" echo   requirements.txt: OK
if not exist "requirements.txt" echo   requirements.txt: NOT FOUND
if exist "models\SR.onnx" echo   models\SR.onnx: OK
if not exist "models\SR.onnx" echo   models\SR.onnx: not found (optional)
echo.

echo [Port 8765]
netstat -ano | findstr ":8765" >nul
if errorlevel 1 echo   free
if not errorlevel 1 echo   in use; server may already be running
echo.

echo Check finished.
echo If you see Python 3.13 or newer, install 64-bit Python 3.12
echo and run 启动服务.bat again.
echo.
pause
exit /b 0
