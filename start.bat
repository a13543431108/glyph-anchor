@echo off
cd /d "%~dp0"
title 字形检索工作台

echo ============================================
echo   字形检索工作台  正在准备启动
echo   第一次运行需要装依赖，约 3-5 分钟
echo   之后每次启动约 10 秒
echo ============================================
echo.

where python >nul 2>nul
if errorlevel 1 goto nopython

if exist ".venv\Scripts\python.exe" goto deps
echo [1/3] 正在创建运行环境...
python -m venv .venv
if errorlevel 1 goto venvfail

:deps
echo [2/3] 正在检查依赖，首次会下载，请耐心等待...
".venv\Scripts\python.exe" -m pip install -r requirements.txt --quiet --disable-pip-version-check
if errorlevel 1 echo [提示] 依赖安装可能失败，若稍后无法启动，请检查网络后重跑本脚本。

echo [3/3] 正在启动...
echo.
echo   浏览器会自动打开工作台。
echo   若没有自动打开，请手动访问 http://127.0.0.1:5000/workbench
echo   关闭这个黑窗口即可停止程序。
echo.
".venv\Scripts\python.exe" app.py
pause
exit /b 0

:nopython
echo [错误] 这台电脑没有安装 Python。
echo 请先安装 Python 3.10 或更高版本： https://www.python.org/downloads/
echo 安装时务必勾选 Add python.exe to PATH。
pause
exit /b 1

:venvfail
echo [错误] 创建运行环境失败，请把上面的报错整段发给我。
pause
exit /b 1