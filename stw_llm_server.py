"""
STW-LLM Server - 本地大语言模型服务器
类似LM Studio，支持GGUF模型加载、GPU加速、OpenAI兼容API
"""

import os
import sys
import json
import time
import logging
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Optional, List, Dict
from urllib.parse import parse_qs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
    ]
)
logger = logging.getLogger("STW-LLM")

BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
if getattr(sys, 'frozen', False):
    BASE_DIR = Path(os.path.dirname(sys.executable))
MODELS_DIR = BASE_DIR / "gguf_models"
CONFIG_FILE = BASE_DIR / "config" / "llm_server_config.json"

for d in [MODELS_DIR, BASE_DIR / "config"]:
    d.mkdir(parents=True, exist_ok=True)


class LLMEngine:
    def __init__(self):
        self.model = None
        self.model_name = ""
        self.model_path = ""
        self.loaded = False
        self.loading = False
        self.n_gpu_layers = 0
        self.n_ctx = 4096
        self.gpu_info = self._detect_gpu()
        self.chat_history: List[Dict] = []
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
                logger.info(f"[Config] Loaded: auto_load={self._auto_load}, last_model={self._last_model_path}")
                if self._auto_load and self._last_model_path:
                    self.load_model_async(self._last_model_path, self._last_n_gpu, self._last_n_ctx)
            except Exception as e:
                logger.warning(f"[Config] Load failed: {e}")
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
        except Exception as e:
            logger.warning(f"[Config] Save failed: {e}")

    def _detect_gpu(self) -> Dict:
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

    def list_models(self) -> List[Dict]:
        models = []
        if MODELS_DIR.exists():
            for f in MODELS_DIR.iterdir():
                if f.suffix == ".gguf":
                    size_mb = round(f.stat().st_size / 1024**2, 1)
                    models.append({
                        "name": f.stem,
                        "filename": f.name,
                        "path": str(f),
                        "size_mb": size_mb,
                        "loaded": self.loaded and self.model_path == str(f),
                    })
        return sorted(models, key=lambda x: x["name"])

    def load_model(self, model_path: str, n_gpu_layers: int = -1, n_ctx: int = 4096) -> Dict:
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
            logger.info(f"[LLM] Loading {self.model_name} (gpu_layers={n_gpu_layers}, ctx={n_ctx})...")

            self.model = Llama(
                model_path=str(path),
                n_ctx=n_ctx,
                n_gpu_layers=n_gpu_layers,
                verbose=False,
                chat_format="chatml",
            )

            self.loaded = True
            self.loading = False
            self._save_config()
            logger.info(f"[LLM] Model loaded: {self.model_name}")
            return {"success": True, "model": self.model_name}

        except Exception as e:
            self.loading = False
            logger.error(f"[LLM] Load failed: {e}")
            return {"error": str(e)}

    def load_model_async(self, model_path: str, n_gpu_layers: int = -1, n_ctx: int = 4096):
        def _load():
            self.load_model(model_path, n_gpu_layers, n_ctx)
        threading.Thread(target=_load, daemon=True).start()

    def unload_model(self) -> Dict:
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

        logger.info(f"[LLM] Unloaded: {name}")
        return {"success": True, "unloaded": name}

    def chat(self, messages: List[Dict], max_tokens: int = 512, temperature: float = 0.7,
             top_p: float = 0.9, stream: bool = False) -> Dict:
        if not self.loaded or not self.model:
            return {"error": "No model loaded"}

        t_start = time.time()
        try:
            result = self.model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stream=stream,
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
            logger.error(f"[LLM] Chat failed: {e}")
            return {"error": str(e)}

    def complete(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7,
                 top_p: float = 0.9) -> Dict:
        if not self.loaded or not self.model:
            return {"error": "No model loaded"}

        try:
            result = self.model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            return result
        except Exception as e:
            logger.error(f"[LLM] Complete failed: {e}")
            return {"error": str(e)}

    def get_status(self) -> Dict:
        self.refresh_gpu_info()
        uptime = int(time.time() - self.start_time)
        return {
            "loaded": self.loaded,
            "loading": self.loading,
            "model_name": self.model_name,
            "model_path": self.model_path,
            "n_gpu_layers": self.n_gpu_layers,
            "n_ctx": self.n_ctx,
            "gpu": self.gpu_info,
            "models_available": len(self.list_models()),
            "total_requests": self.total_requests,
            "total_tokens": self.total_tokens,
            "uptime_s": uptime,
            "auto_load": self._auto_load,
        }

    def add_to_history(self, role: str, content: str):
        self.chat_history.append({"role": role, "content": content})
        if len(self.chat_history) > self.max_history * 2:
            self.chat_history = self.chat_history[-self.max_history:]

    def clear_history(self):
        self.chat_history = []

    def set_auto_load(self, enabled: bool):
        self._auto_load = enabled
        self._save_config()


engine = LLMEngine()


class LLMHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        logger.info(f"[HTTP] {args[0] if args else ''}")

    def _send_json(self, data, code=200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _send_html(self, html):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(html.encode("utf-8"))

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

        if path == "/" or path == "/index.html":
            self._send_html(LLM_WEB_UI)
        elif path == "/v1/models":
            models = engine.list_models()
            self._send_json({
                "object": "list",
                "data": [
                    {
                        "id": m["name"],
                        "object": "model",
                        "owned_by": "local",
                        "size_mb": m["size_mb"],
                    }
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
        else:
            self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        path = self.path.split("?")[0]

        if path == "/v1/chat/completions":
            self._handle_chat_completions()
        elif path == "/v1/completions":
            self._handle_completions()
        elif path == "/api/load":
            self._handle_load()
        elif path == "/api/unload":
            self._handle_unload()
        elif path == "/api/chat":
            self._handle_simple_chat()
        elif path == "/api/history/clear":
            engine.clear_history()
            self._send_json({"success": True})
        elif path == "/api/autload":
            data = self._read_json()
            engine.set_auto_load(data.get("enabled", False))
            self._send_json({"success": True, "auto_load": engine._auto_load})
        else:
            self._send_json({"error": "Not found"}, 404)

    def _handle_chat_completions(self):
        data = self._read_json()
        messages = data.get("messages", [])
        max_tokens = data.get("max_tokens", 512)
        temperature = data.get("temperature", 0.7)
        top_p = data.get("top_p", 0.9)
        stream = data.get("stream", False)
        model = data.get("model", "")

        if not engine.loaded:
            self._send_json({"error": {"message": "No model loaded", "type": "server_error"}}, 503)
            return

        if stream:
            self._handle_streaming_chat(messages, max_tokens, temperature, top_p)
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
            "choices": [
                {
                    "index": 0,
                    "message": result["choices"][0]["message"],
                    "finish_reason": result["choices"][0].get("finish_reason", "stop"),
                }
            ],
            "usage": result.get("usage", {}),
        }
        if "_perf" in result:
            response["perf"] = result["_perf"]
        self._send_json(response)

    def _handle_streaming_chat(self, messages, max_tokens, temperature, top_p):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        chat_id = f"chatcmpl-{int(time.time())}"

        try:
            for chunk in engine.model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stream=True,
            ):
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                finish_reason = chunk.get("choices", [{}])[0].get("finish_reason")

                sse_data = {
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": engine.model_name,
                    "choices": [{
                        "index": 0,
                        "delta": delta,
                        "finish_reason": finish_reason,
                    }],
                }
                self.wfile.write(f"data: {json.dumps(sse_data, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()

            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except Exception as e:
            logger.error(f"[LLM] Streaming failed: {e}")
            err_data = json.dumps({"error": str(e)}, ensure_ascii=False)
            self.wfile.write(f"data: {err_data}\n\n".encode("utf-8"))
            self.wfile.flush()

    def _handle_completions(self):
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
            "id": f"cmpl-{int(time.time())}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": engine.model_name,
            "choices": [
                {
                    "index": 0,
                    "text": result["choices"][0]["text"],
                    "finish_reason": result["choices"][0].get("finish_reason", "stop"),
                }
            ],
            "usage": result.get("usage", {}),
        }
        self._send_json(response)

    def _handle_load(self):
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

    def _handle_unload(self):
        result = engine.unload_model()
        self._send_json(result)

    def _handle_simple_chat(self):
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


LLM_WEB_UI = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>STW-LLM Server</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#0a0a0f;color:#e0e0e0;height:100vh;display:flex;flex-direction:column;overflow:hidden}
.header{display:flex;align-items:center;justify-content:space-between;padding:12px 24px;background:linear-gradient(135deg,#0d0d15,#1a1a2e);border-bottom:1px solid #1a1a2e}
.header h1{font-size:18px;background:linear-gradient(90deg,#00ff88,#00ccff);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.header .subtitle{font-size:11px;color:#666;margin-top:2px}
.header .status-badge{padding:4px 12px;border-radius:12px;font-size:11px;font-weight:bold}
.status-badge.ready{background:#0f2f1f;color:#00ff88;border:1px solid #00ff8844}
.status-badge.offline{background:#2f1f0f;color:#ff8844;border:1px solid #ff884444}
.status-badge.loading{background:#1f1f2f;color:#8888ff;border:1px solid #8888ff44;animation:pulse 1.5s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.5}}
.main{flex:1;display:flex;overflow:hidden}
.left-panel{width:320px;background:#0d0d15;border-right:1px solid #1a1a2e;display:flex;flex-direction:column;overflow:hidden}
.panel-title{padding:12px 16px;font-size:13px;color:#00ff88;font-weight:bold;border-bottom:1px solid #1a1a2e;display:flex;justify-content:space-between;align-items:center}
.panel-title button{background:#00ff8822;color:#00ff88;border:1px solid #00ff8844;padding:4px 10px;border-radius:4px;cursor:pointer;font-size:11px}
.panel-title button:hover{background:#00ff8844}
.model-list{flex:1;overflow-y:auto;padding:8px}
.model-item{padding:10px 12px;margin-bottom:6px;background:#1a1a2e;border-radius:6px;cursor:pointer;border:1px solid transparent;transition:all 0.2s}
.model-item:hover{border-color:#00ff8844}
.model-item.active{border-color:#00ff88;background:#0f2f1f}
.model-item .name{color:#00ccff;font-weight:bold;font-size:13px;margin-bottom:3px}
.model-item .meta{color:#666;font-size:11px}
.model-item .badge{display:inline-block;padding:1px 6px;border-radius:3px;font-size:10px;margin-left:6px}
.badge.loaded{background:#00ff8822;color:#00ff88}
.gpu-info{padding:12px 16px;border-top:1px solid #1a1a2e;font-size:11px}
.gpu-info .label{color:#666;margin-bottom:4px}
.gpu-info .value{color:#00ff88;font-weight:bold}
.gpu-bar{height:6px;background:#1a1a2e;border-radius:3px;margin-top:4px;overflow:hidden}
.gpu-bar-fill{height:100%;border-radius:3px;transition:width 0.5s}
.gpu-bar-fill.low{background:#00ff88}
.gpu-bar-fill.mid{background:#ffaa00}
.gpu-bar-fill.high{background:#ff4444}
.perf-bar{padding:8px 16px;border-top:1px solid #1a1a2e;font-size:11px;color:#666;display:flex;gap:12px;flex-wrap:wrap}
.perf-bar .stat{display:flex;align-items:center;gap:4px}
.perf-bar .stat .val{color:#00ccff;font-weight:bold}
.right-panel{flex:1;display:flex;flex-direction:column;overflow:hidden}
.chat-area{flex:1;overflow-y:auto;padding:20px}
.msg{margin-bottom:16px;max-width:80%;animation:fadeIn 0.3s}
@keyframes fadeIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
.msg.user{margin-left:auto}
.msg .bubble{padding:10px 14px;border-radius:12px;font-size:14px;line-height:1.6;white-space:pre-wrap;word-break:break-word}
.msg.user .bubble{background:#1a3a5e;color:#e0e0e0;border-bottom-right-radius:4px}
.msg.assistant .bubble{background:#1a1a2e;color:#e0e0e0;border-bottom-left-radius:4px}
.msg .role{font-size:10px;color:#666;margin-bottom:3px}
.msg.user .role{text-align:right}
.msg .perf-tag{font-size:10px;color:#555;margin-top:3px}
.input-area{padding:16px;border-top:1px solid #1a1a2e;display:flex;gap:10px;align-items:flex-end}
.input-area textarea{flex:1;background:#1a1a2e;border:1px solid #2a2a4e;border-radius:8px;padding:10px 14px;color:#e0e0e0;font-size:14px;resize:none;min-height:44px;max-height:120px;font-family:inherit;outline:none;transition:border-color 0.2s}
.input-area textarea:focus{border-color:#00ff88}
.input-area button{background:linear-gradient(135deg,#00ff88,#00ccaa);color:#0a0a0f;border:none;padding:10px 20px;border-radius:8px;cursor:pointer;font-weight:bold;font-size:13px;transition:all 0.2s;white-space:nowrap}
.input-area button:hover{transform:scale(1.02);box-shadow:0 0 12px #00ff8844}
.input-area button:disabled{opacity:0.4;cursor:not-allowed;transform:none;box-shadow:none}
.settings-row{display:flex;gap:8px;padding:8px 16px;border-top:1px solid #1a1a2e;font-size:11px;align-items:center;flex-wrap:wrap}
.settings-row label{color:#666;display:flex;align-items:center;gap:4px}
.settings-row input,.settings-row select{background:#1a1a2e;border:1px solid #2a2a4e;color:#e0e0e0;padding:3px 8px;border-radius:4px;font-size:11px}
.settings-row input[type=number]{width:70px}
.settings-row input[type=range]{width:80px}
.settings-row .btn-sm{padding:3px 8px;border-radius:4px;cursor:pointer;font-size:10px;border:1px solid #2a2a4e;background:#1a1a2e;color:#888}
.settings-row .btn-sm:hover{border-color:#ff8844;color:#ff8844}
.settings-row .btn-sm.active{border-color:#00ff88;color:#00ff88;background:#0f2f1f}
.empty-state{display:flex;flex-direction:column;align-items:center;justify-content:center;height:100%;color:#444}
.empty-state .icon{font-size:48px;margin-bottom:12px}
.empty-state p{font-size:14px;margin-bottom:4px}
.empty-state small{font-size:11px;color:#333}
</style>
</head>
<body>
<div class="header">
  <div>
    <h1>STW-LLM Server</h1>
    <div class="subtitle">Local LLM Server with GPU Acceleration</div>
  </div>
  <div id="statusBadge" class="status-badge offline">OFFLINE</div>
</div>
<div class="main">
  <div class="left-panel">
    <div class="panel-title">
      <span>Models</span>
      <div style="display:flex;gap:4px">
        <button onclick="refreshModels()">Refresh</button>
        <button onclick="unloadModel()" style="color:#ff8844;border-color:#ff884444">Unload</button>
      </div>
    </div>
    <div class="model-list" id="modelList">
      <div class="empty-state"><div class="icon">📦</div><p>No models found</p><small>Put .gguf files in gguf_models/</small></div>
    </div>
    <div class="gpu-info" id="gpuInfo">
      <div class="label">GPU Status</div>
      <div id="gpuText">Detecting...</div>
      <div class="gpu-bar"><div class="gpu-bar-fill low" id="gpuBar" style="width:0%"></div></div>
    </div>
    <div class="perf-bar" id="perfBar">
      <div class="stat">Requests: <span class="val" id="statReqs">0</span></div>
      <div class="stat">Tokens: <span class="val" id="statTokens">0</span></div>
      <div class="stat">Uptime: <span class="val" id="statUptime">0s</span></div>
    </div>
  </div>
  <div class="right-panel">
    <div class="settings-row">
      <label>GPU Layers: <input type="number" id="gpuLayers" value="-1" min="-1" max="200" title="-1=all GPU, 0=CPU only"></label>
      <label>Context: <select id="ctxSize"><option value="2048">2048</option><option value="4096" selected>4096</option><option value="8192">8192</option></select></label>
      <label>Temp: <input type="range" id="temperature" min="0" max="2" step="0.1" value="0.7"><span id="tempVal">0.7</span></label>
      <label>Max Tokens: <input type="number" id="maxTokens" value="512" min="32" max="4096"></label>
      <button class="btn-sm" id="autoLoadBtn" onclick="toggleAutoLoad()">Auto-Load: OFF</button>
      <button class="btn-sm" onclick="clearHistory()">Clear Chat</button>
    </div>
    <div class="chat-area" id="chatArea">
      <div class="empty-state">
        <div class="icon">🤖</div>
        <p>Load a model to start chatting</p>
        <small>Select a model from the left panel</small>
      </div>
    </div>
    <div class="input-area">
      <textarea id="chatInput" placeholder="Type a message..." rows="1" onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendMessage()}"></textarea>
      <button id="sendBtn" onclick="sendMessage()" disabled>Send</button>
    </div>
  </div>
</div>
<script>
let currentModel = '';
let busy = false;
let autoLoad = false;

async function api(path, method='GET', body=null) {
    const opts = {method, headers:{'Content-Type':'application/json'}};
    if (body) opts.body = JSON.stringify(body);
    const res = await fetch(path, opts);
    return res.json();
}

async function refreshModels() {
    const data = await api('/api/models');
    const list = document.getElementById('modelList');
    const models = data.models || [];
    if (!models.length) {
        list.innerHTML = '<div class="empty-state"><div class="icon">📦</div><p>No models found</p><small>Put .gguf files in gguf_models/</small></div>';
        return;
    }
    list.innerHTML = models.map(m => `
        <div class="model-item ${m.loaded?'active':''}" onclick="loadModel('${m.path}', '${m.name}')">
            <div class="name">${m.name}${m.loaded?'<span class="badge loaded">LOADED</span>':''}</div>
            <div class="meta">${m.size_mb} MB</div>
        </div>
    `).join('');
}

async function loadModel(path, name) {
    if (busy) return;
    busy = true;
    const nGpu = parseInt(document.getElementById('gpuLayers').value);
    const nCtx = parseInt(document.getElementById('ctxSize').value);
    updateStatus('loading', `Loading ${name}...`);
    const result = await api('/api/load', 'POST', {path, n_gpu_layers: nGpu, n_ctx: nCtx});
    pollLoading(name);
}

async function pollLoading(name) {
    const check = async () => {
        const status = await api('/api/status');
        if (status.loaded) {
            currentModel = name;
            updateStatus('ready', `${name} (GPU: ${status.n_gpu_layers})`);
            document.getElementById('sendBtn').disabled = false;
            refreshModels();
            refreshGpu();
            busy = false;
        } else if (status.loading) {
            setTimeout(check, 1000);
        } else {
            updateStatus('offline', 'Load failed');
            document.getElementById('sendBtn').disabled = true;
            busy = false;
        }
    };
    setTimeout(check, 1000);
}

async function unloadModel() {
    if (busy || !currentModel) return;
    busy = true;
    await api('/api/unload', 'POST');
    currentModel = '';
    updateStatus('offline', 'OFFLINE');
    document.getElementById('sendBtn').disabled = true;
    refreshModels();
    refreshGpu();
    busy = false;
}

function updateStatus(state, text) {
    const badge = document.getElementById('statusBadge');
    badge.className = 'status-badge ' + state;
    badge.textContent = text;
}

async function refreshGpu() {
    const gpu = await api('/api/gpu');
    const text = document.getElementById('gpuText');
    const bar = document.getElementById('gpuBar');
    if (gpu.available) {
        const used = gpu.vram_total_gb - gpu.vram_free_gb;
        const pct = Math.round(used / gpu.vram_total_gb * 100);
        text.innerHTML = `<span class="value">${gpu.name}</span><br>VRAM: ${used.toFixed(1)}GB / ${gpu.vram_total_gb.toFixed(1)}GB (${pct}%)`;
        bar.style.width = pct + '%';
        bar.className = 'gpu-bar-fill ' + (pct < 50 ? 'low' : pct < 80 ? 'mid' : 'high');
    } else {
        text.innerHTML = '<span style="color:#ff8844">No GPU detected (CPU mode)</span>';
        bar.style.width = '0%';
    }
}

async function refreshPerf() {
    try {
        const perf = await api('/api/perf');
        document.getElementById('statReqs').textContent = perf.total_requests;
        document.getElementById('statTokens').textContent = perf.total_tokens;
        const s = perf.uptime_s;
        document.getElementById('statUptime').textContent = s > 3600 ? Math.floor(s/3600)+'h' : s > 60 ? Math.floor(s/60)+'m' : s+'s';
    } catch(e) {}
}

async function toggleAutoLoad() {
    autoLoad = !autoLoad;
    const btn = document.getElementById('autoLoadBtn');
    btn.textContent = 'Auto-Load: ' + (autoLoad ? 'ON' : 'OFF');
    btn.className = 'btn-sm' + (autoLoad ? ' active' : '');
    await api('/api/autload', 'POST', {enabled: autoLoad});
}

async function clearHistory() {
    await api('/api/history/clear', 'POST');
    const area = document.getElementById('chatArea');
    area.innerHTML = '<div class="empty-state"><div class="icon">🤖</div><p>Chat cleared</p><small>Start a new conversation</small></div>';
}

async function sendMessage() {
    const input = document.getElementById('chatInput');
    const text = input.value.trim();
    if (!text || busy) return;

    busy = true;
    input.value = '';
    input.style.height = '44px';
    document.getElementById('sendBtn').disabled = true;

    addMessage('user', text);

    const temp = parseFloat(document.getElementById('temperature').value);
    const maxTok = parseInt(document.getElementById('maxTokens').value);

    const msgDiv = addStreamingMessage();

    try {
        const response = await fetch('/v1/chat/completions', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                model: currentModel,
                messages: [{role:'user', content:text}],
                max_tokens: maxTok,
                temperature: temp,
                stream: true,
            }),
        });

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let fullContent = '';
        let perfInfo = '';

        while (true) {
            const {done, value} = await reader.read();
            if (done) break;

            const chunk = decoder.decode(value);
            const lines = chunk.split('\n');

            for (const line of lines) {
                if (line.startsWith('data: ') && line !== 'data: [DONE]') {
                    try {
                        const data = JSON.parse(line.slice(6));
                        const delta = data.choices?.[0]?.delta?.content || '';
                        if (delta) {
                            fullContent += delta;
                            updateStreamingMessage(msgDiv, fullContent);
                        }
                    } catch(e) {}
                }
            }
        }

        if (!fullContent) {
            const nonStreamRes = await api('/api/chat', 'POST', {text});
            fullContent = nonStreamRes.response || 'No response';
            if (nonStreamRes.perf) {
                perfInfo = `${nonStreamRes.perf.tokens_per_s} tok/s | ${nonStreamRes.perf.elapsed_s}s`;
            }
        }

        finalizeStreamingMessage(msgDiv, fullContent, perfInfo);
    } catch(e) {
        updateStreamingMessage(msgDiv, 'Error: ' + e.message);
    }

    busy = false;
    document.getElementById('sendBtn').disabled = !currentModel;
    input.focus();
}

function addMessage(role, content) {
    const area = document.getElementById('chatArea');
    const empty = area.querySelector('.empty-state');
    if (empty) empty.remove();

    const div = document.createElement('div');
    div.className = 'msg ' + role;
    div.innerHTML = `<div class="role">${role === 'user' ? 'You' : 'AI'}</div><div class="bubble">${escapeHtml(content)}</div>`;
    area.appendChild(div);
    area.scrollTop = area.scrollHeight;
}

function addStreamingMessage() {
    const area = document.getElementById('chatArea');
    const empty = area.querySelector('.empty-state');
    if (empty) empty.remove();

    const div = document.createElement('div');
    div.className = 'msg assistant';
    div.id = 'streaming';
    div.innerHTML = '<div class="role">AI</div><div class="bubble" style="color:#aaa">▌</div>';
    area.appendChild(div);
    area.scrollTop = area.scrollHeight;
    return div;
}

function updateStreamingMessage(div, content) {
    const bubble = div.querySelector('.bubble');
    if (bubble) {
        bubble.innerHTML = escapeHtml(content) + '<span style="color:#00ff88">▌</span>';
        bubble.style.color = '#e0e0e0';
    }
    const area = document.getElementById('chatArea');
    area.scrollTop = area.scrollHeight;
}

function finalizeStreamingMessage(div, content, perfInfo) {
    const bubble = div.querySelector('.bubble');
    if (bubble) {
        bubble.innerHTML = escapeHtml(content);
        bubble.style.color = '#e0e0e0';
    }
    if (perfInfo) {
        const perf = document.createElement('div');
        perf.className = 'perf-tag';
        perf.textContent = perfInfo;
        div.appendChild(perf);
    }
    div.id = '';
}

function escapeHtml(s) {
    return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/\n/g,'<br>');
}

document.getElementById('temperature').addEventListener('input', e => {
    document.getElementById('tempVal').textContent = e.target.value;
});

document.getElementById('chatInput').addEventListener('input', function() {
    this.style.height = '44px';
    this.style.height = Math.min(this.scrollHeight, 120) + 'px';
});

refreshModels();
refreshGpu();
setInterval(refreshGpu, 5000);
setInterval(refreshModels, 10000);
setInterval(refreshPerf, 3000);

(async () => {
    try {
        const status = await api('/api/status');
        if (status.auto_load) {
            autoLoad = true;
            const btn = document.getElementById('autoLoadBtn');
            btn.textContent = 'Auto-Load: ON';
            btn.className = 'btn-sm active';
        }
    } catch(e) {}
})();
</script>
</body>
</html>
"""


def main():
    host = "0.0.0.0"
    port = 8080

    for arg in sys.argv[1:]:
        if arg.startswith("--port="):
            port = int(arg.split("=")[1])
        elif arg.startswith("--host="):
            host = arg.split("=")[1]

    server = HTTPServer((host, port), LLMHandler)
    logger.info("=" * 50)
    logger.info("  STW-LLM Server")
    logger.info("  Local LLM Server with GPU Acceleration")
    logger.info("=" * 50)
    logger.info(f"  Web UI:    http://localhost:{port}")
    logger.info(f"  API:       http://localhost:{port}/v1/chat/completions")
    logger.info(f"  Models:    http://localhost:{port}/v1/models")
    logger.info(f"  GPU:       {'Available' if engine.gpu_info['available'] else 'Not detected (CPU mode)'}")
    if engine.gpu_info["available"]:
        logger.info(f"  GPU Name:  {engine.gpu_info['name']}")
        logger.info(f"  VRAM:      {engine.gpu_info['vram_free_gb']:.1f}GB free / {engine.gpu_info['vram_total_gb']:.1f}GB total")
    logger.info("=" * 50)
    logger.info("  Put .gguf model files in: F:\\trae--aidamoxing\\gguf_models\\")
    logger.info("=" * 50)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Server stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
