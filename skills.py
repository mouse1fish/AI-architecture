"""
STW-TA Skills Integration
集成Windows-MCP、ai-search、mcp-chrome、视觉识别、3D建模的核心功能
"""

import base64
import json
import logging
import os
import shutil
import subprocess
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from io import BytesIO

logger = logging.getLogger(__name__)

try:
    from vision_skill import VisionSkills
    VISION_AVAILABLE = True
except ImportError:
    VISION_AVAILABLE = False
    logger.warning("Vision skill not available")

try:
    from ls3d_mcp.ls3d_tools import LS3DSkills
    LS3D_AVAILABLE = True
except ImportError:
    LS3D_AVAILABLE = False
    logger.warning("LS3D skill not available")

class WindowsSkills:
    """Windows系统控制技能 - 来自Windows-MCP"""
    
    def __init__(self):
        self.name = "Windows Control"
        self.description = "控制Windows系统：截图、执行命令、鼠标键盘操作"
        self.available = self._check_availability()
    
    def _check_availability(self) -> bool:
        return os.name == 'nt'
    
    def execute_powershell(self, command: str, timeout: int = 30) -> Tuple[str, int]:
        """执行PowerShell命令"""
        try:
            utf8_command = (
                "$OutputEncoding = [System.Text.Encoding]::UTF8; "
                "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
                f"{command}"
            )
            encoded = base64.b64encode(utf8_command.encode("utf-16le")).decode("ascii")
            env = os.environ.copy()
            env["NO_COLOR"] = "1"
            
            try:
                import winreg
                with winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE,
                    r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
                ) as machine_key:
                    machine_path = winreg.QueryValueEx(machine_key, "PATH")[0]
                    if ".EXE" not in env.get("PATHEXT", ""):
                        env["PATHEXT"] = winreg.QueryValueEx(machine_key, "PATHEXT")[0]
                try:
                    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as user_key:
                        user_path = winreg.QueryValueEx(user_key, "PATH")[0]
                except FileNotFoundError:
                    user_path = ""
                env["PATH"] = ";".join(filter(None, [machine_path, user_path, env.get("PATH", "")]))
            except Exception:
                pass
            
            shell = "pwsh" if shutil.which("pwsh") else "powershell"
            args = [shell, "-NoProfile", "-EncodedCommand", encoded]
            
            result = subprocess.run(
                args,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=timeout,
                cwd=os.path.expanduser("~"),
                env=env,
            )
            
            stdout = result.stdout.decode("utf-8", errors="replace") if result.stdout else ""
            stderr = result.stderr.decode("utf-8", errors="replace") if result.stderr else ""
            return stdout or stderr, result.returncode
        except subprocess.TimeoutExpired:
            return "Command execution timed out", 1
        except Exception as e:
            return f"Command execution failed: {e}", 1
    
    def take_screenshot(self, region: Tuple[int, int, int, int] = None) -> Optional[str]:
        """截图并返回base64编码的图片"""
        try:
            from PIL import ImageGrab, Image
            bbox = region if region else None
            screenshot = ImageGrab.grab(bbox=bbox)
            buffer = BytesIO()
            screenshot.save(buffer, format="PNG", quality=85)
            img_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
            return img_base64
        except Exception as e:
            logger.error(f"Screenshot failed: {e}")
            return None
    
    def mouse_click(self, x: int, y: int, button: str = "left", clicks: int = 1) -> bool:
        """鼠标点击"""
        try:
            import pyautogui
            pyautogui.click(x=x, y=y, button=button, clicks=clicks)
            return True
        except Exception as e:
            logger.error(f"Mouse click failed: {e}")
            return False
    
    def mouse_move(self, x: int, y: int, duration: float = 0.3) -> bool:
        """鼠标移动"""
        try:
            import pyautogui
            pyautogui.moveTo(x=x, y=y, duration=duration)
            return True
        except Exception as e:
            logger.error(f"Mouse move failed: {e}")
            return False
    
    def keyboard_type(self, text: str, interval: float = 0.05) -> bool:
        """键盘输入"""
        try:
            import pyautogui
            pyautogui.write(text, interval=interval)
            return True
        except Exception as e:
            logger.error(f"Keyboard type failed: {e}")
            return False
    
    def keyboard_hotkey(self, *keys: str) -> bool:
        """键盘快捷键"""
        try:
            import pyautogui
            pyautogui.hotkey(*keys)
            return True
        except Exception as e:
            logger.error(f"Keyboard hotkey failed: {e}")
            return False
    
    def get_screen_size(self) -> Tuple[int, int]:
        """获取屏幕尺寸"""
        try:
            import pyautogui
            return pyautogui.size()
        except:
            return (1920, 1080)
    
    def list_processes(self) -> List[Dict]:
        """列出运行中的进程"""
        output, code = self.execute_powershell(
            "Get-Process | Select-Object Id, ProcessName, CPU, WorkingSet | ConvertTo-Json"
        )
        if code == 0:
            try:
                processes = json.loads(output)
                if isinstance(processes, dict):
                    processes = [processes]
                return processes[:20]
            except:
                pass
        return []
    
    def kill_process(self, pid: int = None, name: str = None) -> bool:
        """终止进程"""
        if pid:
            cmd = f"Stop-Process -Id {pid} -Force"
        elif name:
            cmd = f"Stop-Process -Name '{name}' -Force"
        else:
            return False
        _, code = self.execute_powershell(cmd)
        return code == 0


class WebSearchSkills:
    """网络搜索技能 - 来自ai-search"""
    
    def __init__(self):
        self.name = "Web Search"
        self.description = "多源网络搜索：网页、图片、视频、学术"
        self.available = self._check_availability()
    
    def _check_availability(self) -> bool:
        try:
            import requests
            return True
        except:
            return False
    
    def search_web(self, query: str, max_results: int = 5) -> List[Dict]:
        """网页搜索（使用DuckDuckGo）"""
        try:
            import requests
            url = "https://api.duckduckgo.com/"
            params = {
                "q": query,
                "format": "json",
                "no_html": 1,
                "skip_disambig": 1,
            }
            response = requests.get(url, params=params, timeout=10)
            data = response.json()
            
            results = []
            if data.get("AbstractText"):
                results.append({
                    "title": "Summary",
                    "url": data.get("AbstractURL", ""),
                    "snippet": data.get("AbstractText", ""),
                    "source": "DuckDuckGo"
                })
            
            for topic in data.get("RelatedTopics", [])[:max_results-1]:
                if isinstance(topic, dict) and "Text" in topic:
                    results.append({
                        "title": topic.get("FirstURL", "").split("/")[-1] if topic.get("FirstURL") else "",
                        "url": topic.get("FirstURL", ""),
                        "snippet": topic.get("Text", ""),
                        "source": "DuckDuckGo"
                    })
            
            return results
        except Exception as e:
            logger.error(f"Web search failed: {e}")
            return [{"error": str(e)}]
    
    def search_images(self, query: str, max_results: int = 5) -> List[Dict]:
        """图片搜索"""
        try:
            import requests
            url = "https://duckduckgo.com/"
            params = {"q": query}
            response = requests.get(url, params=params, timeout=10)
            vqd = None
            for line in response.text.split("\n"):
                if "vqd" in line:
                    import re
                    match = re.search(r"vqd='(\d+-\d+)'", line)
                    if match:
                        vqd = match.group(1)
                        break
            
            if not vqd:
                return [{"error": "Failed to get search token"}]
            
            url = "https://duckduckgo.com/i.js"
            params = {
                "l": "wt-wt",
                "o": "json",
                "q": query,
                "vqd": vqd,
                "f": ",,,",
                "p": "1",
            }
            headers = {"Referer": "https://duckduckgo.com/"}
            response = requests.get(url, params=params, headers=headers, timeout=10)
            data = response.json()
            
            results = []
            for item in data.get("results", [])[:max_results]:
                results.append({
                    "title": item.get("title", ""),
                    "url": item.get("image", ""),
                    "thumbnail": item.get("thumbnail", ""),
                    "source": item.get("source", ""),
                })
            return results
        except Exception as e:
            logger.error(f"Image search failed: {e}")
            return [{"error": str(e)}]
    
    def search_videos(self, query: str, max_results: int = 5) -> List[Dict]:
        """视频搜索（YouTube）"""
        try:
            import requests
            url = "https://inv.nadeko.net/api/v1/search"
            params = {"q": query, "type": "video"}
            response = requests.get(url, params=params, timeout=15)
            data = response.json()
            
            results = []
            for item in data[:max_results]:
                if isinstance(item, dict):
                    results.append({
                        "title": item.get("title", ""),
                        "url": f"https://youtube.com/watch?v={item.get('videoId', '')}",
                        "thumbnail": item.get("videoThumbnails", [{}])[0].get("url", ""),
                        "author": item.get("author", ""),
                        "duration": item.get("lengthSeconds", 0),
                    })
            return results
        except Exception as e:
            logger.error(f"Video search failed: {e}")
            return [{"error": str(e)}]
    
    def fetch_url(self, url: str) -> Dict:
        """获取网页内容"""
        try:
            import requests
            from bs4 import BeautifulSoup
            
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
            response = requests.get(url, headers=headers, timeout=15)
            soup = BeautifulSoup(response.text, "html.parser")
            
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
            
            text = soup.get_text(separator="\n", strip=True)
            text = "\n".join(line for line in text.split("\n") if line.strip())
            
            return {
                "url": url,
                "title": soup.title.string if soup.title else "",
                "content": text[:5000],
                "success": True
            }
        except Exception as e:
            return {"url": url, "error": str(e), "success": False}


class BrowserSkills:
    """浏览器控制技能 - 来自mcp-chrome"""
    
    def __init__(self):
        self.name = "Browser Control"
        self.description = "浏览器自动化：打开网页、截图、执行脚本"
        self.chrome_path = self._find_chrome()
        self.available = self.chrome_path is not None
    
    def _find_chrome(self) -> Optional[str]:
        """查找Chrome路径"""
        paths = [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            os.path.expanduser(r"~\AppData\Local\Google\Chrome\Application\chrome.exe"),
        ]
        for path in paths:
            if os.path.exists(path):
                return path
        return None
    
    def open_url(self, url: str, incognito: bool = False) -> bool:
        """打开URL"""
        if not self.chrome_path:
            return False
        try:
            args = [self.chrome_path]
            if incognito:
                args.append("--incognito")
            args.append(url)
            subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception as e:
            logger.error(f"Open URL failed: {e}")
            return False
    
    def search_and_open(self, query: str) -> bool:
        """搜索并打开结果"""
        search_url = f"https://www.google.com/search?q={query}"
        return self.open_url(search_url)
    
    def get_bookmarks(self) -> List[Dict]:
        """获取Chrome书签"""
        bookmark_path = os.path.expanduser(
            r"~\AppData\Local\Google\Chrome\User Data\Default\Bookmarks"
        )
        if not os.path.exists(bookmark_path):
            return []
        
        try:
            with open(bookmark_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            bookmarks = []
            def extract_bookmarks(node, path=""):
                if node.get("type") == "url":
                    bookmarks.append({
                        "name": node.get("name", ""),
                        "url": node.get("url", ""),
                        "path": path
                    })
                elif node.get("type") == "folder":
                    for child in node.get("children", []):
                        extract_bookmarks(child, f"{path}/{node.get('name', '')}")
            
            for root in ["bookmark_bar", "other", "synced"]:
                if root in data.get("roots", {}):
                    extract_bookmarks(data["roots"][root])
            
            return bookmarks[:50]
        except Exception as e:
            logger.error(f"Get bookmarks failed: {e}")
            return []


class SkillManager:
    """技能管理器 - 统一管理所有技能"""
    
    def __init__(self, thought_stream=None):
        self.thought_stream = thought_stream
        self.windows = WindowsSkills()
        self.web_search = WebSearchSkills()
        self.browser = BrowserSkills()
        self.vision = VisionSkills() if VISION_AVAILABLE else None
        self.ls3d = LS3DSkills(thought_stream) if LS3D_AVAILABLE else None
        self.skills = {
            "windows": self.windows,
            "web_search": self.web_search,
            "browser": self.browser,
        }
        if self.vision:
            self.skills["vision"] = self.vision
        if self.ls3d:
            self.skills["ls3d"] = self.ls3d
    
    def get_available_skills(self) -> List[Dict]:
        """获取可用技能列表"""
        return [
            {
                "name": skill.name,
                "description": skill.description,
                "available": skill.available
            }
            for skill in self.skills.values()
        ]
    
    def execute_skill(self, skill_name: str, action: str, **kwargs) -> Any:
        """执行技能动作"""
        if skill_name not in self.skills:
            return {"error": f"Unknown skill: {skill_name}"}
        
        skill = self.skills[skill_name]
        if not skill.available:
            return {"error": f"Skill not available: {skill_name}"}
        
        if self.thought_stream:
            self.thought_stream.think(f"Executing: {skill_name}.{action}", "skill")
        
        try:
            method = getattr(skill, action, None)
            if method is None:
                return {"error": f"Unknown action: {action}"}
            
            result = method(**kwargs)
            
            if self.thought_stream:
                self.thought_stream.think(f"Skill executed: {skill_name}.{action}", "skill")
            
            return result
        except Exception as e:
            error_msg = f"Skill execution failed: {e}"
            if self.thought_stream:
                self.thought_stream.think(error_msg, "error")
            return {"error": error_msg}
    
    def auto_execute(self, user_input: str, image_data: str = None) -> Dict:
        """根据用户输入自动判断并执行技能"""
        result = {"executed": False, "skill": None, "action": None, "result": None}
        lower_input = user_input.lower()
        
        if image_data and self.vision:
            if any(kw in lower_input for kw in ["识别", "分析图片", "看图", "图片", "图像", "recognize", "analyze image"]):
                if self.thought_stream:
                    self.thought_stream.think(f"Auto-triggering vision recognition", "skill")
                
                vision_result = self.vision.recognize_image(image_data, user_input)
                result = {
                    "executed": True,
                    "skill": "vision",
                    "action": "recognize_image",
                    "result": vision_result
                }
                return result
        
        if self.ls3d and any(kw in lower_input for kw in ["建3d模型", "生成3d模型", "3d建模", "创建模型", "逻辑模型", "create 3d", "build model", "建模", "建模型", "做模型", "造模型"]):
            if self.thought_stream:
                self.thought_stream.think(f"Auto-triggering 3D modeling", "skill")
            
            model_result = self.ls3d.create_model(
                name=user_input[:20],
                logic_content=user_input,
                weight=0.5
            )
            result = {
                "executed": True,
                "skill": "ls3d",
                "action": "create_model",
                "result": model_result
            }
            return result
        
        if self.ls3d and any(kw in lower_input for kw in ["查看模型", "模型列表", "模型详情", "list model", "get model"]):
            if self.thought_stream:
                self.thought_stream.think(f"Auto-triggering model list", "skill")
            
            list_result = self.ls3d.list_models()
            result = {
                "executed": True,
                "skill": "ls3d",
                "action": "list_models",
                "result": list_result
            }
            return result
        
        if any(kw in lower_input for kw in ["搜索", "search", "查一下", "查查", "找一下"]):
            query = user_input
            for kw in ["搜索", "search", "查一下", "查查", "找一下"]:
                query = query.replace(kw, "").strip()
            
            if query:
                if self.thought_stream:
                    self.thought_stream.think(f"Auto-triggering web search: {query}", "skill")
                
                search_result = self.web_search.search_web(query)
                result = {
                    "executed": True,
                    "skill": "web_search",
                    "action": "search_web",
                    "query": query,
                    "result": search_result
                }
        
        elif any(kw in lower_input for kw in ["截图", "screenshot", "截屏"]):
            if self.thought_stream:
                self.thought_stream.think("Auto-triggering screenshot", "skill")
            
            screenshot = self.windows.take_screenshot()
            result = {
                "executed": True,
                "skill": "windows",
                "action": "take_screenshot",
                "result": {"screenshot": screenshot[:100] + "..." if screenshot else None}
            }
        
        elif any(kw in lower_input for kw in ["打开网页", "open url", "访问"]):
            import re
            url_match = re.search(r'https?://[^\s]+', user_input)
            if url_match:
                url = url_match.group(0)
                if self.thought_stream:
                    self.thought_stream.think(f"Auto-triggering browser open: {url}", "skill")
                
                success = self.browser.open_url(url)
                result = {
                    "executed": True,
                    "skill": "browser",
                    "action": "open_url",
                    "url": url,
                    "result": {"success": success}
                }
        
        elif any(kw in lower_input for kw in ["执行命令", "run command", "powershell", "cmd"]):
            import re
            cmd_match = re.search(r'["\'](.+?)["\']', user_input)
            if cmd_match:
                cmd = cmd_match.group(1)
                if self.thought_stream:
                    self.thought_stream.think(f"Auto-triggering PowerShell: {cmd[:30]}...", "skill")
                
                output, code = self.windows.execute_powershell(cmd)
                result = {
                    "executed": True,
                    "skill": "windows",
                    "action": "execute_powershell",
                    "command": cmd,
                    "result": {"output": output[:500], "exit_code": code}
                }
        
        return result
    
    def build_skill_prompt(self) -> str:
        """构建技能说明提示词"""
        prompt = "[Available Skills]\n"
        for name, skill in self.skills.items():
            status = "✓" if skill.available else "✗"
            prompt += f"- {skill.name} [{status}]: {skill.description}\n"
        prompt += "\nSkills are auto-triggered based on context.\n"
        return prompt
