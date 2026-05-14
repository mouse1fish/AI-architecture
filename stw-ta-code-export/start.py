"""
STW-TA 一键启动器
自动关闭旧服务器并启动新服务器
"""

import os
import sys
import subprocess
import time
import socket

def is_port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('localhost', port)) == 0

def kill_port_process(port):
    if not is_port_in_use(port):
        return
    
    try:
        result = subprocess.run(
            f'netstat -ano | findstr :{port}',
            shell=True,
            capture_output=True,
            text=True
        )
        
        pids = set()
        for line in result.stdout.strip().split('\n'):
            if line:
                parts = line.split()
                if len(parts) >= 5:
                    pids.add(parts[-1])
        
        for pid in pids:
            if pid.isdigit():
                subprocess.run(f'taskkill /F /PID {pid}', shell=True, capture_output=True)
                print(f"已关闭进程 PID: {pid}")
                
    except Exception as e:
        print(f"关闭进程时出错: {e}")

def main():
    print("=" * 50)
    print("STW-TA 一键启动器")
    print("=" * 50)
    print()
    
    port = 8000
    
    print(f"检查端口 {port}...")
    if is_port_in_use(port):
        print(f"端口 {port} 被占用，正在关闭旧服务器...")
        kill_port_process(port)
        time.sleep(1)
    
    print("启动 STW-TA 服务器...")
    print(f"浏览器访问: http://localhost:{port}")
    print()
    print("按 Ctrl+C 停止服务器")
    print("-" * 50)
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    web_chat_path = os.path.join(script_dir, "web_chat.py")
    
    if not os.path.exists(web_chat_path):
        print(f"错误: 找不到 {web_chat_path}")
        input("按回车键退出...")
        return
    
    try:
        subprocess.run([sys.executable, web_chat_path])
    except KeyboardInterrupt:
        print("\n服务器已停止")
    except Exception as e:
        print(f"启动失败: {e}")
        input("按回车键退出...")

if __name__ == "__main__":
    main()
