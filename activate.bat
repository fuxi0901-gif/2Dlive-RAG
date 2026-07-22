@echo off
chcp 65001 >nul
echo.
echo ============================================
echo   激活数字人项目虚拟环境
echo ============================================
echo.

call "%~dp0.venv\Scripts\activate.bat"

echo Python 路径: %~dp0.venv\Scripts\python.exe
python --version

echo.
echo 虚拟环境已激活！退出请执行: deactivate
echo.
