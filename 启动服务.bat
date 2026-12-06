@echo off
setlocal EnableExtensions
chcp 65001 >nul
title Stream Enhancer - Local Server
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

rem Work from the folder containing server.py, whether this BAT is in the
rem project root or inside the server folder.
cd /d "%~dp0"
if exist "server.py" goto :found
if exist "server\server.py" (
  cd /d "server"
  goto :found
)

echo.
echo [ERROR] server.py not found.
echo Put this BAT in the stream-enhancer folder next to extension, server, tools,
echo or in the server folder.
echo.
pause
exit /b 1

:found
if /i "%~1"=="--check" (
  if exist "%~dp0检查Python环境.bat" (
    call "%~dp0检查Python环境.bat"
    exit /b
  )
  if exist "%~dp0..\检查Python环境.bat" (
    call "%~dp0..\检查Python环境.bat"
    exit /b
  )
  echo [ERROR] 检查Python环境.bat not found.
  pause
  exit /b 1
)

echo.
echo Stream Enhancer - local server
echo Project: "%CD%"
echo.
echo Tip: run 检查Python环境.bat for a Python environment check.
echo.

rem Stream Enhancer needs 64-bit Python 3.10-3.12.
rem onnxruntime currently has no wheels for Python 3.13+.
set "PY_CMD="
for %%V in (3.12 3.11 3.10) do (
  if not defined PY_CMD (
    py -%%V --version >nul 2>nul
    if not errorlevel 1 set "PY_CMD=py -%%V"
  )
)
if not defined PY_CMD (
  where python >nul 2>nul
  if not errorlevel 1 (
    python -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>nul
    if not errorlevel 1 set "PY_CMD=python"
  )
)
if not defined PY_CMD (
  echo [ERROR] No compatible Python found.
  echo Stream Enhancer needs 64-bit Python 3.10, 3.11, or 3.12.
  echo onnxruntime does not provide wheels for Python 3.13+ yet.
  echo.
  echo Install Python 3.12 64-bit from:
  echo https://www.python.org/downloads/
  echo During installation, check "Add python.exe to PATH".
  echo.
  echo Or run this in a new terminal:
  echo   winget install -e --id Python.Python.3.12 --scope user
  echo Then close this window and run this BAT again.
  echo.
  pause
  exit /b 1
)

%PY_CMD% -c "import sys, platform; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) and platform.architecture()[0] == '64bit' else 1)" >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python was found, but it is not 64-bit 3.10-3.12.
  echo Install 64-bit Python 3.12 from https://www.python.org/downloads/
  echo and check "Add python.exe to PATH".
  echo.
  pause
  exit /b 1
)

rem Recreate .venv if it was made with an unsupported Python (e.g. 3.13).
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>nul
  if errorlevel 1 (
    echo Existing .venv uses an unsupported Python. Recreating...
    rmdir /s /q ".venv"
    if exist ".venv" (
      echo [ERROR] Could not remove .venv.
      echo Close programs using it, or delete the server\.venv folder manually.
      echo.
      pause
      exit /b 1
    )
  )
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment .venv ...
  %PY_CMD% -m venv .venv
  if errorlevel 1 (
    echo [ERROR] Failed to create .venv.
    echo Check that Python 3.10-3.12 64-bit is installed correctly.
    echo If you installed Python from the Microsoft Store, install it
    echo from https://www.python.org/downloads/ instead and check PATH.
    echo.
    pause
    exit /b 1
  )
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
  echo [ERROR] Failed to activate .venv.
  echo Delete the .venv folder and run this BAT again.
  echo.
  pause
  exit /b 1
)

python -c "import numpy, cv2, websockets, onnxruntime" >nul 2>nul
if errorlevel 1 (
  echo Installing dependencies. The first run can take several minutes...
  python -m pip install --disable-pip-version-check -r requirements.txt
  if errorlevel 1 (
    echo.
    echo [ERROR] Dependency installation failed.
    echo Check network access and Python version, then run this BAT again.
    echo.
    pause
    exit /b 1
  )
)

echo.
echo Starting server...
echo Keep this window open while using the extension.
echo Copy the token printed below into the extension popup:
echo Connection settings - Token.
echo.
echo To use an enhance model, put it at server\models\SR.onnx,
echo or drag an .onnx file onto this BAT.
echo For the 4x model, set MAX HEIGHT to 270p in the extension popup.
echo.

if not "%~1"=="" (
  echo Using model: "%~1"
  python server.py --enhance-model "%~1" --max-out-height 1080
) else if exist "models\SR.onnx" (
  echo Using model: "models\SR.onnx"
  python server.py --enhance-model "models\SR.onnx" --max-out-height 1080
) else (
  echo No models\SR.onnx found - using built-in denoise only.
  python server.py
)

set "EXITCODE=%ERRORLEVEL%"
echo.
echo Server stopped. Exit code: %EXITCODE%
echo Press any key to close this window.
pause >nul
exit /b %EXITCODE%
