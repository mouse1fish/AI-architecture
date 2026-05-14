@echo off
echo ==========================================
echo STW-TA EXE打包工具
echo ==========================================
echo.
echo 正在安装打包工具...
pip install pyinstaller -q
echo.
echo 正在打包...
pyinstaller --onefile --windowed --name "STW-TA启动器" --clean start.py
echo.
echo ==========================================
if exist "dist\STW-TA启动器.exe" (
    echo 打包成功!
    echo EXE位置: %cd%\dist\STW-TA启动器.exe
    echo.
    echo 你可以把这个exe文件复制到任意位置使用
) else (
    echo 打包失败，请检查错误信息
)
echo ==========================================
pause
