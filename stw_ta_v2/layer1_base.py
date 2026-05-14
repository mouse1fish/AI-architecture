"""
STW-TA 2.0 第一层：跨平台兼容底层
硬件抽象、系统适配、存储抽象、网络抽象、标准化MCP工具接口
"""

import os
import sys
import json
import time
import shutil
import hashlib
import logging
import platform
import threading
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime
from pathlib import Path

logger = logging.getLogger("STW-TA")


class HardwareAbstraction:
    def __init__(self):
        self.platform = platform.system()
        self.arch = platform.machine()
        self.cpu_count = os.cpu_count() or 4
        self._gpu_info = None

    def get_gpu_info(self) -> Dict:
        if self._gpu_info:
            return self._gpu_info
        self._gpu_info = {"available": False, "name": "CPU", "vram_mb": 0}
        try:
            import torch
            if torch.cuda.is_available():
                self._gpu_info = {
                    "available": True,
                    "name": torch.cuda.get_device_name(0),
                    "vram_mb": torch.cuda.get_device_properties(0).total_mem // (1024 * 1024),
                    "cuda_version": torch.version.cuda,
                }
        except Exception:
            pass
        return self._gpu_info

    def get_system_memory_mb(self) -> int:
        try:
            import psutil
            return psutil.virtual_memory().total // (1024 * 1024)
        except Exception:
            return 8192

    def get_optimal_workers(self) -> int:
        gpu = self.get_gpu_info()
        if gpu["available"]:
            vram = gpu["vram_mb"]
            if vram >= 24000:
                return min(self.cpu_count, 8)
            elif vram >= 8000:
                return min(self.cpu_count, 4)
        return min(self.cpu_count, 2)

    def get_device(self) -> str:
        gpu = self.get_gpu_info()
        if gpu["available"]:
            return "cuda"
        return "cpu"

    def get_precision_level(self) -> int:
        gpu = self.get_gpu_info()
        if not gpu["available"]:
            return 0
        vram = gpu["vram_mb"]
        if vram >= 24000:
            return 2
        elif vram >= 8000:
            return 1
        return 0


class StorageAbstraction:
    BASE_PATH = Path(r"F:\trae--aidamoxing")

    def __init__(self):
        self.paths = {
            "hot": self.BASE_PATH / "memory_hot",
            "warm": self.BASE_PATH / "memory_warm",
            "cold": self.BASE_PATH / "memory_cold",
            "archive": self.BASE_PATH / "memory_archive",
            "models_3d": self.BASE_PATH / "memory_3d_models",
            "gaussian": self.BASE_PATH / "memory_gaussian",
            "logs": self.BASE_PATH / "logs",
            "temp": self.BASE_PATH / "temp",
            "config": self.BASE_PATH / "config",
            "cache": self.BASE_PATH / "cache",
            "semantic_index": self.BASE_PATH / "semantic_index",
        }
        for p in self.paths.values():
            p.mkdir(parents=True, exist_ok=True)

    def get_path(self, category: str) -> Path:
        return self.paths.get(category, self.BASE_PATH)

    def write_json(self, category: str, filename: str, data: Dict) -> Path:
        path = self.paths[category] / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return path

    def read_json(self, category: str, filename: str) -> Optional[Dict]:
        path = self.paths[category] / filename
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def list_files(self, category: str, pattern: str = "*") -> List[Path]:
        return sorted(self.paths[category].glob(pattern))

    def delete_file(self, category: str, filename: str) -> bool:
        path = self.paths[category] / filename
        if path.exists():
            path.unlink()
            return True
        return False

    def get_storage_usage(self) -> Dict[str, int]:
        usage = {}
        for name, path in self.paths.items():
            total = 0
            if path.exists():
                for f in path.rglob("*"):
                    if f.is_file():
                        total += f.stat().st_size
            usage[name] = total
        return usage


class MCPToolInterface(ABC):
    tool_name: str = ""
    tool_version: str = "1.0"
    tool_description: str = ""

    @abstractmethod
    def execute(self, action: str, **kwargs) -> Dict:
        pass

    @abstractmethod
    def get_capabilities(self) -> List[str]:
        pass

    def get_info(self) -> Dict:
        return {
            "name": self.tool_name,
            "version": self.tool_version,
            "description": self.tool_description,
            "capabilities": self.get_capabilities(),
        }


class MCPRegistry:
    def __init__(self):
        self._tools: Dict[str, MCPToolInterface] = {}

    def register(self, tool: MCPToolInterface):
        self._tools[tool.tool_name] = tool
        logger.info(f"[MCP] Registered tool: {tool.tool_name} v{tool.tool_version}")

    def unregister(self, tool_name: str):
        if tool_name in self._tools:
            del self._tools[tool_name]

    def get_tool(self, tool_name: str) -> Optional[MCPToolInterface]:
        return self._tools.get(tool_name)

    def execute(self, tool_name: str, action: str, **kwargs) -> Dict:
        tool = self._tools.get(tool_name)
        if not tool:
            return {"success": False, "error": f"Tool not found: {tool_name}"}
        try:
            return tool.execute(action, **kwargs)
        except Exception as e:
            return {"success": False, "error": str(e)}

    def list_tools(self) -> List[Dict]:
        return [tool.get_info() for tool in self._tools.values()]


class NetworkAbstraction:
    def __init__(self):
        self._server = None
        self._port = 8000

    def is_port_available(self, port: int) -> bool:
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            return s.connect_ex(('localhost', port)) != 0

    def cleanup_port(self, port: int):
        import subprocess
        try:
            if sys.platform == "win32":
                result = subprocess.run(
                    ['netstat', '-ano'],
                    capture_output=True, text=True,
                    encoding='gbk', errors='ignore'
                )
                killed = set()
                for line in result.stdout.splitlines():
                    if f':{port}' in line and 'LISTENING' in line:
                        parts = line.split()
                        if len(parts) >= 5:
                            pid = parts[-1]
                            if pid.isdigit() and pid not in killed:
                                subprocess.run(['taskkill', '/F', '/PID', pid], capture_output=True)
                                killed.add(pid)
                if killed:
                    time.sleep(1)
        except Exception as e:
            logger.warning(f"Port cleanup skipped: {e}")


class STWTABaseLayer:
    def __init__(self):
        self.hardware = HardwareAbstraction()
        self.storage = StorageAbstraction()
        self.mcp_registry = MCPRegistry()
        self.network = NetworkAbstraction()
        self._start_time = time.time()

    def get_system_info(self) -> Dict:
        return {
            "platform": self.hardware.platform,
            "arch": self.hardware.arch,
            "cpu_count": self.hardware.cpu_count,
            "gpu": self.hardware.get_gpu_info(),
            "device": self.hardware.get_device(),
            "precision_level": self.hardware.get_precision_level(),
            "optimal_workers": self.hardware.get_optimal_workers(),
            "storage_usage": self.storage.get_storage_usage(),
            "uptime_seconds": int(time.time() - self._start_time),
            "mcp_tools": self.mcp_registry.list_tools(),
        }

    def health_check(self) -> Dict:
        gpu = self.hardware.get_gpu_info()
        storage = self.storage.get_storage_usage()
        total_storage = sum(storage.values())
        return {
            "status": "healthy",
            "gpu_available": gpu["available"],
            "storage_total_mb": total_storage // (1024 * 1024),
            "tools_registered": len(self.mcp_registry.list_tools()),
            "timestamp": datetime.now().isoformat(),
        }


base_layer = STWTABaseLayer()
