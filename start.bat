@echo off
chcp 65001 >nul
title 水印批量去除工具 (LaMa AI)
cd /d "%~dp0"

echo ========================================
echo   水印批量去除工具 v2.0 - LaMa AI
echo ========================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] 创建虚拟环境...
    python -m venv .venv
    if not exist ".venv\Scripts\python.exe" (
        echo [错误] 虚拟环境创建失败，请检查 Python 是否已安装
        pause
        exit /b 1
    )
    echo.
    echo [2/3] 首次安装依赖（torch 约2GB，请耐心等待）...
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
    .venv\Scripts\python -m pip install iopaint
    echo.
    echo [3/3] 启动服务...
) else (
    .venv\Scripts\python -c "import fastapi, torch, iopaint" 2>nul
    if errorlevel 1 (
        echo [2/3] 检测到依赖缺失，正在补装...
        .venv\Scripts\python -m pip install -r requirements.txt
        .venv\Scripts\python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
        .venv\Scripts\python -m pip install iopaint
        echo.
        echo [3/3] 启动服务...
    ) else (
        echo 依赖检查通过，直接启动...
        echo.
    )
)

echo.
echo ========================================
echo   访问: http://localhost:8000
echo   按 Ctrl+C 停止
echo ========================================
echo.

.venv\Scripts\python -m uvicorn app:app --host 0.0.0.0 --port 8000

echo.
echo 服务已停止
pause
