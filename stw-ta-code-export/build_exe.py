"""
打包脚本 - 将STW-TA启动器打包成exe
运行此脚本需要先安装: pip install pyinstaller
"""

import os
import subprocess
import sys

def main():
    print("STW-TA 打包工具")
    print("=" * 50)
    
    try:
        import PyInstaller
    except ImportError:
        print("正在安装 PyInstaller...")
        subprocess.run([sys.executable, "-m", "pip", "install", "pyinstaller", "-q"])
    
    print("正在打包...")
    
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--onefile",
        "--windowed",
        "--name", "STW-TA启动器",
        "--clean",
        "start.py"
    ]
    
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        exe_path = os.path.join("dist", "STW-TA启动器.exe")
        if os.path.exists(exe_path):
            print()
            print("=" * 50)
            print("打包成功!")
            print(f"EXE文件位置: {os.path.abspath(exe_path)}")
            print("=" * 50)
        else:
            print("打包完成，但找不到exe文件")
    else:
        print("打包失败")
    
    input("按回车键退出...")

if __name__ == "__main__":
    main()
