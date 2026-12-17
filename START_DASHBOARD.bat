@echo off
cd /d "%~dp0"
py -m pip install flask pandas numpy joblib scikit-learn==1.9.1
if errorlevel 1 (
  echo Package installation failed. Take a screenshot of this window.
  pause
  exit /b 1
)
py server.py
pause
