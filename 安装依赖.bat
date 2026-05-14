@echo off
chcp 65001 >nul
title STW-TA 依赖安装
echo ==================================================
echo STW-TA 3D建模系统 - 依赖安装
echo ==================================================
echo.
cd /d "%~dp0"

echo [1/4] 正在安装核心依赖...
pip install Pillow pyautogui beautifulsoup4 -i https://mirrors.aliyun.com/pypi/simple/
if %errorlevel% neq 0 (
    echo 阿里云镜像失败，尝试清华镜像...
    pip install Pillow pyautogui beautifulsoup4 -i https://pypi.tuna.tsinghua.edu.cn/simple/
)

echo.
echo [2/4] 正在安装3D建模依赖...
pip install trimesh pygltflib numpy -i https://mirrors.aliyun.com/pypi/simple/
if %errorlevel% neq 0 (
    echo 阿里云镜像失败，尝试清华镜像...
    pip install trimesh pygltflib numpy -i https://pypi.tuna.tsinghua.edu.cn/simple/
)

echo.
echo [3/4] 正在安装AI模型依赖...
pip install transformers safetensors accelerate -i https://mirrors.aliyun.com/pypi/simple/
if %errorlevel% neq 0 (
    echo 阿里云镜像失败，尝试清华镜像...
    pip install transformers safetensors accelerate -i https://pypi.tuna.tsinghua.edu.cn/simple/
)

echo.
echo [4/4] 正在安装PyTorch (如已安装可跳过)...
pip install torch --index-url https://download.pytorch.org/whl/cu118
if %errorlevel% neq 0 (
    echo PyTorch安装失败，尝试CPU版本...
    pip install torch -i https://mirrors.aliyun.com/pypi/simple/
)

echo.
echo ==================================================
echo 依赖安装完成！
echo ==================================================
echo.
echo 现在可以双击 "启动服务器.bat" 启动系统
echo.
pause
