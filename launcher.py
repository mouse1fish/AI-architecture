"""
STW-TA 3DGS 高斯泼溅3D世界 - EXE启动入口
启动LLM服务器 + 主服务器并自动打开浏览器
"""

import os
import sys
import time
import json
import socket
import threading
import subprocess
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs


def is_port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('localhost', port)) == 0


def kill_port_process(port):
    if not is_port_in_use(port):
        return
    try:
        result = subprocess.run(
            f'netstat -ano | findstr :{port}',
            shell=True, capture_output=True, text=True,
            encoding='gbk', errors='ignore'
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
    except Exception:
        pass


def open_browser(url):
    time.sleep(3)
    for _ in range(60):
        if is_port_in_use(8000):
            webbrowser.open(url)
            return
        time.sleep(0.5)


_llm_engine_ref = None


class InlineLLMHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, data, code=200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _read_json(self):
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        engine = _llm_engine_ref
        if engine is None:
            self._send_json({"error": "Engine not initialized"}, 500)
            return

        if path == "/v1/models":
            models = engine.list_models()
            self._send_json({
                "object": "list",
                "data": [
                    {"id": m["name"], "object": "model", "owned_by": "local", "size_mb": m["size_mb"]}
                    for m in models
                ]
            })
        elif path == "/api/status":
            self._send_json(engine.get_status())
        elif path == "/api/models":
            self._send_json({"models": engine.list_models()})
        elif path == "/api/gpu":
            engine.refresh_gpu_info()
            self._send_json(engine.gpu_info)
        elif path == "/api/history":
            self._send_json({"history": engine.chat_history})
        elif path == "/api/perf":
            self._send_json({
                "total_requests": engine.total_requests,
                "total_tokens": engine.total_tokens,
                "uptime_s": int(time.time() - engine.start_time),
            })
        elif path == "/" or path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"<html><body><h2>STW-LLM Server (Inline)</h2><p>Running</p></body></html>")
        else:
            self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        path = self.path.split("?")[0]
        engine = _llm_engine_ref
        if engine is None:
            self._send_json({"error": "Engine not initialized"}, 500)
            return

        if path == "/v1/chat/completions":
            self._handle_chat_completions(engine)
        elif path == "/v1/completions":
            self._handle_completions(engine)
        elif path == "/api/load":
            self._handle_load(engine)
        elif path == "/api/unload":
            result = engine.unload_model()
            self._send_json(result)
        elif path == "/api/chat":
            self._handle_simple_chat(engine)
        elif path == "/api/history/clear":
            engine.clear_history()
            self._send_json({"success": True})
        elif path == "/api/autoload":
            data = self._read_json()
            engine.set_auto_load(data.get("enabled", False))
            self._send_json({"success": True, "auto_load": engine._auto_load})
        else:
            self._send_json({"error": "Not found"}, 404)

    def _handle_chat_completions(self, engine):
        data = self._read_json()
        messages = data.get("messages", [])
        max_tokens = data.get("max_tokens", 512)
        temperature = data.get("temperature", 0.7)
        top_p = data.get("top_p", 0.9)
        stream = data.get("stream", False)

        if not engine.loaded:
            self._send_json({"error": {"message": "No model loaded", "type": "server_error"}}, 503)
            return

        if stream:
            self._handle_streaming_chat(engine, messages, max_tokens, temperature, top_p)
            return

        result = engine.chat(messages, max_tokens, temperature, top_p, False)
        if "error" in result:
            self._send_json({"error": {"message": result["error"], "type": "server_error"}}, 500)
            return

        response = {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": engine.model_name,
            "choices": [{
                "index": 0,
                "message": result["choices"][0]["message"],
                "finish_reason": result["choices"][0].get("finish_reason", "stop"),
            }],
            "usage": result.get("usage", {}),
        }
        if "_perf" in result:
            response["perf"] = result["_perf"]
        self._send_json(response)

    def _handle_streaming_chat(self, engine, messages, max_tokens, temperature, top_p):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        chat_id = f"chatcmpl-{int(time.time())}"
        try:
            for chunk in engine.model.create_chat_completion(
                messages=messages, max_tokens=max_tokens,
                temperature=temperature, top_p=top_p, stream=True,
            ):
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                finish_reason = chunk.get("choices", [{}])[0].get("finish_reason")
                sse_data = {
                    "id": chat_id, "object": "chat.completion.chunk",
                    "created": int(time.time()), "model": engine.model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                }
                self.wfile.write(f"data: {json.dumps(sse_data, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except Exception as e:
            err_data = json.dumps({"error": str(e)}, ensure_ascii=False)
            self.wfile.write(f"data: {err_data}\n\n".encode("utf-8"))
            self.wfile.flush()

    def _handle_completions(self, engine):
        data = self._read_json()
        prompt = data.get("prompt", "")
        max_tokens = data.get("max_tokens", 512)
        temperature = data.get("temperature", 0.7)
        top_p = data.get("top_p", 0.9)

        if not engine.loaded:
            self._send_json({"error": {"message": "No model loaded", "type": "server_error"}}, 503)
            return

        result = engine.complete(prompt, max_tokens, temperature, top_p)
        if "error" in result:
            self._send_json({"error": {"message": result["error"], "type": "server_error"}}, 500)
            return

        response = {
            "id": f"cmpl-{int(time.time())}", "object": "text_completion",
            "created": int(time.time()), "model": engine.model_name,
            "choices": [{"index": 0, "text": result["choices"][0]["text"],
                         "finish_reason": result["choices"][0].get("finish_reason", "stop")}],
            "usage": result.get("usage", {}),
        }
        self._send_json(response)

    def _handle_load(self, engine):
        data = self._read_json()
        model_path = data.get("path", "")
        n_gpu = data.get("n_gpu_layers", -1)
        n_ctx = data.get("n_ctx", 4096)

        if not model_path:
            models = engine.list_models()
            if models:
                model_path = models[0]["path"]
            else:
                self._send_json({"error": "No model path specified and no models found"})
                return

        engine.load_model_async(model_path, n_gpu, n_ctx)
        self._send_json({"status": "loading", "model": Path(model_path).stem})

    def _handle_simple_chat(self, engine):
        data = self._read_json()
        text = data.get("text", "")
        if not text:
            self._send_json({"error": "No text provided"}, 400)
            return
        if not engine.loaded:
            self._send_json({"response": "[模型未加载] 请先在管理页面加载模型", "status": engine.get_status()})
            return
        engine.add_to_history("user", text)
        messages = list(engine.chat_history)
        result = engine.chat(messages, max_tokens=512, temperature=0.7)
        if "error" in result:
            self._send_json({"response": f"[错误] {result['error']}", "status": engine.get_status()})
            return
        content = result["choices"][0]["message"]["content"]
        engine.add_to_history("assistant", content)
        status = engine.get_status()
        perf = result.get("_perf", {})
        self._send_json({"response": content, "status": status, "perf": perf})


def _create_llm_engine(app_dir):
    global _llm_engine_ref

    MODELS_DIR = Path(app_dir) / "gguf_models"
    CONFIG_FILE = Path(app_dir) / "config" / "llm_server_config.json"
    for d in [MODELS_DIR, Path(app_dir) / "config"]:
        d.mkdir(parents=True, exist_ok=True)

    class InlineLLMEngine:
        def __init__(self):
            self.model = None
            self.model_name = ""
            self.model_path = ""
            self.loaded = False
            self.loading = False
            self.n_gpu_layers = 0
            self.n_ctx = 4096
            self.gpu_info = self._detect_gpu()
            self.chat_history = []
            self.max_history = 20
            self.total_tokens = 0
            self.total_requests = 0
            self.start_time = time.time()
            self._load_config()

        def _load_config(self):
            if CONFIG_FILE.exists():
                try:
                    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                        cfg = json.load(f)
                    self._last_model_path = cfg.get("last_model_path", "")
                    self._last_n_gpu = cfg.get("last_n_gpu_layers", -1)
                    self._last_n_ctx = cfg.get("last_n_ctx", 4096)
                    self._auto_load = cfg.get("auto_load", False)
                    if self._auto_load and self._last_model_path:
                        self.load_model_async(self._last_model_path, self._last_n_gpu, self._last_n_ctx)
                except Exception:
                    pass
            else:
                self._last_model_path = ""
                self._last_n_gpu = -1
                self._last_n_ctx = 4096
                self._auto_load = False

        def _save_config(self):
            try:
                cfg = {
                    "last_model_path": self.model_path if self.loaded else self._last_model_path,
                    "last_n_gpu_layers": self.n_gpu_layers if self.loaded else self._last_n_gpu,
                    "last_n_ctx": self.n_ctx if self.loaded else self._last_n_ctx,
                    "auto_load": self._auto_load,
                }
                with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                    json.dump(cfg, f, indent=2)
            except Exception:
                pass

        def _detect_gpu(self):
            info = {"available": False, "name": "N/A", "vram_total_gb": 0, "vram_free_gb": 0}
            try:
                import torch
                if torch.cuda.is_available():
                    info["available"] = True
                    info["name"] = torch.cuda.get_device_name(0)
                    free, total = torch.cuda.mem_get_info(0)
                    info["vram_total_gb"] = round(total / 1024**3, 2)
                    info["vram_free_gb"] = round(free / 1024**3, 2)
            except ImportError:
                pass
            return info

        def refresh_gpu_info(self):
            self.gpu_info = self._detect_gpu()

        def list_models(self):
            models = []
            if MODELS_DIR.exists():
                for f in MODELS_DIR.iterdir():
                    if f.suffix == ".gguf":
                        size_mb = round(f.stat().st_size / 1024**2, 1)
                        models.append({
                            "name": f.stem, "filename": f.name,
                            "path": str(f), "size_mb": size_mb,
                            "loaded": self.loaded and self.model_path == str(f),
                        })
            return sorted(models, key=lambda x: x["name"])

        def load_model(self, model_path, n_gpu_layers=-1, n_ctx=4096):
            if self.loading:
                return {"error": "Model is already loading"}
            if self.loaded:
                self.unload_model()
            self.loading = True
            self.n_ctx = n_ctx
            self.n_gpu_layers = n_gpu_layers
            try:
                from llama_cpp import Llama
                path = Path(model_path)
                if not path.exists():
                    return {"error": f"Model file not found: {model_path}"}
                self.model_name = path.stem
                self.model_path = str(path)
                self.model = Llama(
                    model_path=str(path), n_ctx=n_ctx,
                    n_gpu_layers=n_gpu_layers, verbose=False,
                    chat_format="chatml",
                )
                self.loaded = True
                self.loading = False
                self._save_config()
                return {"success": True, "model": self.model_name}
            except Exception as e:
                self.loading = False
                return {"error": str(e)}

        def load_model_async(self, model_path, n_gpu_layers=-1, n_ctx=4096):
            def _load():
                self.load_model(model_path, n_gpu_layers, n_ctx)
            threading.Thread(target=_load, daemon=True).start()

        def unload_model(self):
            if not self.loaded:
                return {"error": "No model loaded"}
            name = self.model_name
            del self.model
            self.model = None
            self.loaded = False
            self.model_name = ""
            self.model_path = ""
            import gc
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            return {"success": True, "unloaded": name}

        def chat(self, messages, max_tokens=512, temperature=0.7, top_p=0.9, stream=False):
            if not self.loaded or not self.model:
                return {"error": "No model loaded"}
            t_start = time.time()
            try:
                result = self.model.create_chat_completion(
                    messages=messages, max_tokens=max_tokens,
                    temperature=temperature, top_p=top_p, stream=stream,
                )
                t_end = time.time()
                self.total_requests += 1
                usage = result.get("usage", {})
                self.total_tokens += usage.get("total_tokens", 0)
                result["_perf"] = {
                    "elapsed_s": round(t_end - t_start, 2),
                    "tokens_per_s": round(usage.get("completion_tokens", 0) / max(t_end - t_start, 0.001), 1),
                }
                return result
            except Exception as e:
                return {"error": str(e)}

        def complete(self, prompt, max_tokens=512, temperature=0.7, top_p=0.9):
            if not self.loaded or not self.model:
                return {"error": "No model loaded"}
            try:
                result = self.model(prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
                return result
            except Exception as e:
                return {"error": str(e)}

        def get_status(self):
            self.refresh_gpu_info()
            uptime = int(time.time() - self.start_time)
            return {
                "loaded": self.loaded, "loading": self.loading,
                "model_name": self.model_name, "model_path": self.model_path,
                "n_gpu_layers": self.n_gpu_layers, "n_ctx": self.n_ctx,
                "gpu": self.gpu_info, "models_available": len(self.list_models()),
                "total_requests": self.total_requests, "total_tokens": self.total_tokens,
                "uptime_s": uptime, "auto_load": self._auto_load,
            }

        def add_to_history(self, role, content):
            self.chat_history.append({"role": role, "content": content})
            if len(self.chat_history) > self.max_history * 2:
                self.chat_history = self.chat_history[-self.max_history:]

        def clear_history(self):
            self.chat_history = []

        def set_auto_load(self, enabled):
            self._auto_load = enabled
            self._save_config()

    engine = InlineLLMEngine()
    _llm_engine_ref = engine
    return engine


def start_llm_server(app_dir):
    llm_port = 8080
    if getattr(sys, 'frozen', False):
        print("[LLM] EXE模式 - 使用主服务器内置LLM引擎，无需单独启动")
        return True

    if is_port_in_use(llm_port):
        print(f"[LLM] 端口 {llm_port} 已被占用，跳过启动")
        return True

    llm_server_path = os.path.join(app_dir, "stw_llm_server.py")
    if not os.path.exists(llm_server_path):
        print(f"[LLM] 未找到 {llm_server_path}，将使用主服务器内置引擎")
        return False

    print(f"[LLM] 启动LLM服务器... http://localhost:{llm_port}")
    try:
        proc = subprocess.Popen(
            [sys.executable, llm_server_path],
            cwd=app_dir,
            creationflags=subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0
        )
        for _ in range(30):
            if is_port_in_use(llm_port):
                print(f"[LLM] LLM服务器已就绪")
                return True
            time.sleep(0.5)
        print("[LLM] LLM服务器启动超时")
        return False
    except Exception as e:
        print(f"[LLM] 启动失败: {e}")
        return False


def main():
    main_port = 8000
    base_dir = os.path.dirname(os.path.abspath(__file__))

    if getattr(sys, 'frozen', False):
        app_dir = os.path.dirname(sys.executable)
    else:
        app_dir = base_dir

    os.chdir(app_dir)
    sys.path.insert(0, app_dir)

    print("=" * 60)
    print("  STW-TA 3DGS - 高斯泼溅3D世界")
    print("=" * 60)
    print()

    if is_port_in_use(main_port):
        print(f"[主服务器] 端口 {main_port} 被占用，正在关闭...")
        kill_port_process(main_port)
        time.sleep(1)

    llm_ok = start_llm_server(app_dir)

    threading.Thread(target=open_browser, args=(f"http://localhost:{main_port}/3d",), daemon=True).start()

    print()
    print(f"[主服务器] 启动中... http://localhost:{main_port}")
    print(f"  3D世界: http://localhost:{main_port}/3d")
    print(f"  聊天:   http://localhost:{main_port}")
    print(f"  状态:   http://localhost:{main_port}/status")
    if llm_ok:
        print(f"  LLM:    http://localhost:8080")
    print()
    print("按 Ctrl+C 停止所有服务")
    print("-" * 60)

    try:
        from stw_ta_v2_server import main as server_main
        server_main()
    except KeyboardInterrupt:
        print("\n正在停止服务...")
        print("已停止")


if __name__ == "__main__":
    main()
