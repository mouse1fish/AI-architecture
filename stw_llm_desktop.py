"""
STW-LLM Desktop - 本地大语言模型桌面软件
类似LM Studio，PyQt5桌面界面 + 后台API服务器
"""

import os
import sys
import json
import time
import logging
import threading
from pathlib import Path
from typing import Optional, List, Dict
from http.server import HTTPServer, BaseHTTPRequestHandler

from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, \
    QLabel, QPushButton, QListWidget, QListWidgetItem, QTextEdit, QLineEdit, \
    QComboBox, QSpinBox, QSlider, QFormLayout, QGroupBox, QSplitter, QProgressBar, QCheckBox, \
    QSystemTrayIcon, QMenu
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QIcon, QPixmap, QPainter, QFont

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("STW-LLM")

BASE_DIR = Path(r"F:\trae--aidamoxing")
GGUF_DIR = BASE_DIR / "gguf_models"
HF_DIR = BASE_DIR / "modles"
CONFIG_FILE = BASE_DIR / "config" / "llm_server_config.json"

for d in [GGUF_DIR, HF_DIR, BASE_DIR / "config"]:
    d.mkdir(parents=True, exist_ok=True)


class LLMEngine:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.model_name = ""
        self.model_path = ""
        self.model_type = ""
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

    def _is_hf_model_dir(self, d: Path) -> bool:
        if not d.is_dir():
            return False
        if (d / "config.json").exists():
            has_model = any(f.suffix in (".safetensors", ".bin") for f in d.iterdir() if f.is_file())
            if has_model:
                return True
            for sub in d.iterdir():
                if sub.is_dir() and any(f.suffix in (".safetensors", ".bin") for f in sub.iterdir() if f.is_file()):
                    return True
        return False

    def list_models(self) -> List[Dict]:
        models = []
        if GGUF_DIR.exists():
            for f in GGUF_DIR.iterdir():
                if f.suffix == ".gguf":
                    size_mb = round(f.stat().st_size / 1024**2, 1)
                    models.append({
                        "name": f.stem,
                        "filename": f.name,
                        "path": str(f),
                        "size_mb": size_mb,
                        "model_type": "gguf",
                        "loaded": self.loaded and self.model_path == str(f),
                    })
        if HF_DIR.exists():
            if self._is_hf_model_dir(HF_DIR):
                total_size = sum(f.stat().st_size for f in HF_DIR.rglob("*") if f.is_file())
                size_mb = round(total_size / 1024**2, 1)
                arch = ""
                try:
                    with open(HF_DIR / "config.json", "r", encoding="utf-8") as f:
                        cfg = json.load(f)
                    arch = cfg.get("model_type", "")
                    architectures = cfg.get("architectures", [])
                    if architectures:
                        arch = architectures[0]
                except Exception:
                    pass
                models.append({
                    "name": HF_DIR.name,
                    "filename": HF_DIR.name,
                    "path": str(HF_DIR),
                    "size_mb": size_mb,
                    "model_type": "safetensors",
                    "arch": arch,
                    "loaded": self.loaded and self.model_path == str(HF_DIR),
                })
            else:
                for d in HF_DIR.iterdir():
                    if self._is_hf_model_dir(d):
                        total_size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
                        size_mb = round(total_size / 1024**2, 1)
                        arch = ""
                        try:
                            with open(d / "config.json", "r", encoding="utf-8") as f:
                                cfg = json.load(f)
                            arch = cfg.get("model_type", "")
                            architectures = cfg.get("architectures", [])
                            if architectures:
                                arch = architectures[0]
                        except Exception:
                            pass
                        models.append({
                            "name": d.name,
                            "filename": d.name,
                            "path": str(d),
                            "size_mb": size_mb,
                            "model_type": "safetensors",
                            "arch": arch,
                            "loaded": self.loaded and self.model_path == str(d),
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

        path = Path(model_path)
        if not path.exists():
            self.loading = False
            return {"error": f"Path not found: {model_path}"}

        if path.is_dir() and (path / "config.json").exists():
            return self._load_hf_model(str(path), n_ctx)
        elif path.suffix == ".gguf":
            return self._load_gguf_model(str(path), n_gpu_layers, n_ctx)
        else:
            self.loading = False
            return {"error": f"Unknown model format: {model_path}"}

    def _load_gguf_model(self, model_path: str, n_gpu_layers: int, n_ctx: int) -> Dict:
        try:
            from llama_cpp import Llama
            path = Path(model_path)
            self.model_name = path.stem
            self.model_path = str(path)
            self.model_type = "gguf"
            logger.info(f"[LLM] Loading GGUF {self.model_name} (gpu={n_gpu_layers}, ctx={n_ctx})...")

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
            logger.info(f"[LLM] GGUF model loaded: {self.model_name}")
            return {"success": True, "model": self.model_name, "type": "gguf"}

        except Exception as e:
            self.loading = False
            logger.error(f"[LLM] GGUF load failed: {e}")
            return {"error": str(e)}

    def _load_hf_model(self, model_dir: str, n_ctx: int) -> Dict:
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

            path = Path(model_dir)
            self.model_name = path.name
            self.model_path = str(path)
            self.model_type = "safetensors"
            logger.info(f"[LLM] Loading HF {self.model_name}...")

            self.tokenizer = AutoTokenizer.from_pretrained(
                model_dir, trust_remote_code=True
            )

            config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
            architectures = getattr(config, "architectures", [])
            logger.info(f"[LLM] Architecture: {architectures}")

            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_dir,
                    trust_remote_code=True,
                    torch_dtype=dtype,
                    device_map="auto" if torch.cuda.is_available() else None,
                    low_cpu_mem_usage=True,
                )
            except Exception as e:
                logger.warning(f"[LLM] AutoModelForCausalLM failed ({e}), trying AutoModel...")
                from transformers import AutoModel
                self.model = AutoModel.from_pretrained(
                    model_dir,
                    trust_remote_code=True,
                    torch_dtype=dtype,
                    device_map="auto" if torch.cuda.is_available() else None,
                    low_cpu_mem_usage=True,
                )

            self.model.eval()

            self.loaded = True
            self.loading = False
            self._save_config()
            logger.info(f"[LLM] HF model loaded: {self.model_name} ({type(self.model).__name__})")
            return {"success": True, "model": self.model_name, "type": "safetensors"}

        except Exception as e:
            self.loading = False
            logger.error(f"[LLM] HF load failed: {e}")
            return {"error": str(e)}

    def load_model_async(self, model_path: str, n_gpu_layers: int = -1, n_ctx: int = 4096, callback=None):
        def _load():
            result = self.load_model(model_path, n_gpu_layers, n_ctx)
            if callback:
                callback(result)
        threading.Thread(target=_load, daemon=True).start()

    def unload_model(self) -> Dict:
        if not self.loaded:
            return {"error": "No model loaded"}

        name = self.model_name
        mtype = self.model_type
        del self.model
        self.model = None
        self.tokenizer = None
        self.loaded = False
        self.model_name = ""
        self.model_path = ""
        self.model_type = ""

        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

        logger.info(f"[LLM] Unloaded: {name} ({mtype})")
        return {"success": True, "unloaded": name}

    def chat(self, messages: List[Dict], max_tokens: int = 512, temperature: float = 0.7,
             top_p: float = 0.9, stream: bool = False):
        if not self.loaded or not self.model:
            return None

        if self.model_type == "gguf":
            return self._chat_gguf(messages, max_tokens, temperature, top_p, stream)
        elif self.model_type == "safetensors":
            return self._chat_hf(messages, max_tokens, temperature, top_p)
        return None

    def _chat_gguf(self, messages, max_tokens, temperature, top_p, stream):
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
            if not stream:
                usage = result.get("usage", {})
                self.total_tokens += usage.get("total_tokens", 0)
                result["_perf"] = {
                    "elapsed_s": round(t_end - t_start, 2),
                    "tokens_per_s": round(usage.get("completion_tokens", 0) / max(t_end - t_start, 0.001), 1),
                }
            return result
        except Exception as e:
            logger.error(f"[LLM] GGUF chat failed: {e}")
            return None

    def _chat_hf(self, messages, max_tokens, temperature, top_p):
        import torch
        t_start = time.time()
        try:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(text, return_tensors="pt")
            input_len = inputs["input_ids"].shape[1]

            if torch.cuda.is_available():
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature if temperature > 0 else 1.0,
                    top_p=top_p,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            generated_ids = outputs[0][input_len:]
            content = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

            t_end = time.time()
            gen_tokens = len(generated_ids)
            self.total_requests += 1
            self.total_tokens += gen_tokens

            return {
                "choices": [{
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": input_len, "completion_tokens": gen_tokens, "total_tokens": input_len + gen_tokens},
                "_perf": {
                    "elapsed_s": round(t_end - t_start, 2),
                    "tokens_per_s": round(gen_tokens / max(t_end - t_start, 0.001), 1),
                },
            }
        except Exception as e:
            logger.error(f"[LLM] HF chat failed: {e}")
            return None

    def chat_stream(self, messages: List[Dict], max_tokens: int = 512, temperature: float = 0.7,
                    top_p: float = 0.9):
        if not self.loaded or not self.model:
            return
        if self.model_type == "gguf":
            yield from self._stream_gguf(messages, max_tokens, temperature, top_p)
        elif self.model_type == "safetensors":
            yield from self._stream_hf(messages, max_tokens, temperature, top_p)

    def _stream_gguf(self, messages, max_tokens, temperature, top_p):
        try:
            for chunk in self.model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stream=True,
            ):
                yield chunk
        except Exception as e:
            logger.error(f"[LLM] GGUF stream failed: {e}")

    def _stream_hf(self, messages, max_tokens, temperature, top_p):
        import torch
        try:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(text, return_tensors="pt")
            if torch.cuda.is_available():
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

            past_key_values = None
            generated_tokens = 0

            for i in range(max_tokens):
                with torch.no_grad():
                    if past_key_values is None:
                        outputs = self.model(**inputs, use_cache=True)
                    else:
                        next_input = {"input_ids": next_token_id.unsqueeze(0), "past_key_values": past_key_values}
                        if "attention_mask" in inputs:
                            next_input["attention_mask"] = torch.cat([
                                inputs["attention_mask"],
                                torch.ones(1, 1, device=inputs["attention_mask"].device)
                            ], dim=1)
                        outputs = self.model(**next_input, use_cache=True)

                logits = outputs.logits[:, -1, :]
                if temperature > 0:
                    logits = logits / temperature
                    probs = torch.nn.functional.softmax(logits, dim=-1)
                    next_token_id = torch.multinomial(probs, num_samples=1)
                else:
                    next_token_id = logits.argmax(dim=-1, keepdim=True)

                past_key_values = outputs.past_key_values
                generated_tokens += 1

                token_str = self.tokenizer.decode(next_token_id[0], skip_special_tokens=True)

                if next_token_id[0].item() == self.tokenizer.eos_token_id:
                    yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}
                    break

                yield {
                    "choices": [{
                        "delta": {"content": token_str, "role": "assistant"} if i == 0 else {"content": token_str},
                        "finish_reason": None,
                    }]
                }

            self.total_requests += 1
            self.total_tokens += generated_tokens

        except Exception as e:
            logger.error(f"[LLM] HF stream failed: {e}")

    def complete(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7,
                 top_p: float = 0.9) -> Dict:
        if not self.loaded or not self.model:
            return {"error": "No model loaded"}
        try:
            result = self.model(prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
            return result
        except Exception as e:
            return {"error": str(e)}

    def get_status(self) -> Dict:
        self.refresh_gpu_info()
        uptime = int(time.time() - self.start_time)
        return {
            "loaded": self.loaded,
            "loading": self.loading,
            "model_name": self.model_name,
            "model_path": self.model_path,
            "model_type": self.model_type,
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


class APIHandler(BaseHTTPRequestHandler):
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
        if path == "/v1/models":
            models = engine.list_models()
            self._send_json({
                "object": "list",
                "data": [{"id": m["name"], "object": "model", "owned_by": "local", "size_mb": m["size_mb"]} for m in models]
            })
        elif path == "/api/status":
            self._send_json(engine.get_status())
        elif path == "/api/models":
            self._send_json({"models": engine.list_models()})
        elif path == "/api/gpu":
            engine.refresh_gpu_info()
            self._send_json(engine.gpu_info)
        else:
            self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/v1/chat/completions":
            self._handle_chat_completions()
        elif path == "/v1/completions":
            self._handle_completions()
        elif path == "/api/load":
            data = self._read_json()
            engine.load_model_async(data.get("path", ""), data.get("n_gpu_layers", -1), data.get("n_ctx", 4096))
            self._send_json({"status": "loading"})
        elif path == "/api/unload":
            self._send_json(engine.unload_model())
        else:
            self._send_json({"error": "Not found"}, 404)

    def _handle_chat_completions(self):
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
            self._handle_streaming(messages, max_tokens, temperature, top_p)
            return

        result = engine.chat(messages, max_tokens, temperature, top_p, False)
        if result is None:
            self._send_json({"error": {"message": "Chat failed", "type": "server_error"}}, 500)
            return

        response = {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": engine.model_name,
            "choices": [{"index": 0, "message": result["choices"][0]["message"], "finish_reason": result["choices"][0].get("finish_reason", "stop")}],
            "usage": result.get("usage", {}),
        }
        if "_perf" in result:
            response["perf"] = result["_perf"]
        self._send_json(response)

    def _handle_streaming(self, messages, max_tokens, temperature, top_p):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        chat_id = f"chatcmpl-{int(time.time())}"
        try:
            for chunk in engine.chat_stream(messages, max_tokens, temperature, top_p):
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                finish_reason = chunk.get("choices", [{}])[0].get("finish_reason")
                sse_data = {
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": engine.model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                }
                self.wfile.write(f"data: {json.dumps(sse_data, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except Exception as e:
            logger.error(f"[LLM] Streaming failed: {e}")

    def _handle_completions(self):
        data = self._read_json()
        prompt = data.get("prompt", "")
        if not engine.loaded:
            self._send_json({"error": {"message": "No model loaded", "type": "server_error"}}, 503)
            return
        result = engine.complete(prompt, data.get("max_tokens", 512), data.get("temperature", 0.7), data.get("top_p", 0.9))
        if "error" in result:
            self._send_json({"error": {"message": result["error"], "type": "server_error"}}, 500)
            return
        response = {
            "id": f"cmpl-{int(time.time())}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": engine.model_name,
            "choices": [{"index": 0, "text": result["choices"][0]["text"], "finish_reason": result["choices"][0].get("finish_reason", "stop")}],
            "usage": result.get("usage", {}),
        }
        self._send_json(response)


def start_api_server(port=8080):
    server = HTTPServer(("0.0.0.0", port), APIHandler)
    server.serve_forever()


DARK_STYLE = """
QMainWindow, QWidget { background-color: #0a0a0f; color: #e0e0e0; font-family: 'Segoe UI', sans-serif; }
QLabel { color: #e0e0e0; }
QGroupBox { border: 1px solid #1a1a2e; border-radius: 6px; margin-top: 12px; padding-top: 16px; font-weight: bold; color: #00ff88; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; }
QPushButton { background-color: #1a1a2e; color: #e0e0e0; border: 1px solid #2a2a4e; border-radius: 6px; padding: 8px 16px; font-size: 13px; }
QPushButton:hover { border-color: #00ff88; color: #00ff88; }
QPushButton:pressed { background-color: #0f2f1f; }
QPushButton:disabled { color: #444; border-color: #1a1a2e; }
QPushButton#loadBtn { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #00ff88,stop:1 #00ccaa); color: #0a0a0f; font-weight: bold; border: none; }
QPushButton#loadBtn:hover { border: 1px solid #00ff88; }
QPushButton#loadBtn:disabled { background: #1a1a2e; color: #444; }
QPushButton#unloadBtn { background-color: #2f1f0f; color: #ff8844; border-color: #ff884444; }
QPushButton#sendBtn { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #00ff88,stop:1 #00ccaa); color: #0a0a0f; font-weight: bold; border: none; border-radius: 8px; padding: 10px 24px; font-size: 14px; }
QPushButton#sendBtn:hover { border: 1px solid #00ff88; }
QPushButton#sendBtn:disabled { background: #1a1a2e; color: #444; }
QListWidget { background-color: #0d0d15; border: 1px solid #1a1a2e; border-radius: 6px; color: #e0e0e0; outline: none; }
QListWidget::item { padding: 10px 12px; border-bottom: 1px solid #1a1a2e; }
QListWidget::item:hover { background-color: #1a1a2e; }
QListWidget::item:selected { background-color: #0f2f1f; color: #00ff88; border-left: 3px solid #00ff88; }
QTextEdit { background-color: #0d0d15; border: 1px solid #1a1a2e; border-radius: 6px; color: #e0e0e0; padding: 8px; font-size: 14px; }
QTextEdit#chatDisplay { border: none; background-color: #0a0a0f; }
QLineEdit { background-color: #1a1a2e; border: 1px solid #2a2a4e; border-radius: 6px; color: #e0e0e0; padding: 8px 12px; font-size: 14px; }
QLineEdit:focus { border-color: #00ff88; }
QComboBox { background-color: #1a1a2e; border: 1px solid #2a2a4e; border-radius: 4px; color: #e0e0e0; padding: 4px 8px; }
QComboBox::drop-down { border: none; }
QComboBox QAbstractItemView { background-color: #1a1a2e; color: #e0e0e0; selection-background-color: #0f2f1f; }
QSpinBox { background-color: #1a1a2e; border: 1px solid #2a2a4e; border-radius: 4px; color: #e0e0e0; padding: 4px; }
QSlider::groove:horizontal { background: #1a1a2e; height: 6px; border-radius: 3px; }
QSlider::handle:horizontal { background: #00ff88; width: 14px; margin: -4px 0; border-radius: 7px; }
QSlider::sub-page:horizontal { background: #00ff88; border-radius: 3px; }
QProgressBar { background-color: #1a1a2e; border: none; border-radius: 3px; text-align: center; color: #e0e0e0; font-size: 11px; height: 8px; }
QProgressBar::chunk { border-radius: 3px; }
QTabWidget::pane { border: 1px solid #1a1a2e; border-radius: 6px; background: #0a0a0f; }
QTabBar::tab { background: #0d0d15; color: #888; padding: 8px 20px; border: 1px solid #1a1a2e; border-bottom: none; border-top-left-radius: 6px; border-top-right-radius: 6px; }
QTabBar::tab:selected { background: #0a0a0f; color: #00ff88; border-bottom: 2px solid #00ff88; }
QSplitter::handle { background-color: #1a1a2e; width: 2px; }
QScrollArea { border: none; background: transparent; }
QCheckBox { color: #e0e0e0; spacing: 6px; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #2a2a4e; border-radius: 3px; background: #1a1a2e; }
QCheckBox::indicator:checked { background: #00ff88; border-color: #00ff88; }
QStatusBar { background-color: #0d0d15; color: #666; border-top: 1px solid #1a1a2e; font-size: 11px; }
QMenuBar { background-color: #0d0d15; color: #e0e0e0; border-bottom: 1px solid #1a1a2e; }
QMenuBar::item:selected { background-color: #1a1a2e; }
QMenu { background-color: #0d0d15; color: #e0e0e0; border: 1px solid #1a1a2e; }
QMenu::item:selected { background-color: #0f2f1f; color: #00ff88; }
"""


class STWLLMDesktop(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("STW-LLM Desktop")
        self.setMinimumSize(1100, 700)
        self.resize(1280, 800)
        self.setStyleSheet(DARK_STYLE)
        self._chat_busy = False
        self._stream_thread = None

        pixmap = QPixmap(32, 32)
        pixmap.fill(QColor(0, 255, 136))
        painter = QPainter(pixmap)
        painter.setPen(QColor(10, 10, 15))
        painter.setFont(QFont("Arial", 18, QFont.Bold))
        painter.drawText(pixmap.rect(), Qt.AlignCenter, "S")
        painter.end()
        self.setWindowIcon(QIcon(pixmap))

        self._init_ui()
        self._init_tray()
        self._start_api_server()
        self._start_timers()

        if engine._auto_load and engine._last_model_path:
            self._do_load_model(engine._last_model_path, engine._last_n_gpu, engine._last_n_ctx)

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        left = self._build_left_panel()
        splitter.addWidget(left)

        right = self._build_right_panel()
        splitter.addWidget(right)

        splitter.setSizes([340, 940])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        self.statusBar().showMessage("Ready")

    def _build_left_panel(self):
        panel = QWidget()
        panel.setFixedWidth(340)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QLabel("  STW-LLM")
        header.setStyleSheet("font-size:20px;font-weight:bold;padding:16px;background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #00ff88,stop:1 #00ccff);color:#0a0a0f;")
        layout.addWidget(header)

        model_group = QGroupBox("Models")
        model_layout = QVBoxLayout(model_group)

        self.model_list = QListWidget()
        self.model_list.currentItemChanged.connect(self._on_model_selected)
        model_layout.addWidget(self.model_list)

        btn_row = QHBoxLayout()
        self.load_btn = QPushButton("Load Model")
        self.load_btn.setObjectName("loadBtn")
        self.load_btn.clicked.connect(self._on_load_clicked)
        self.load_btn.setEnabled(False)
        btn_row.addWidget(self.load_btn)

        self.unload_btn = QPushButton("Unload")
        self.unload_btn.setObjectName("unloadBtn")
        self.unload_btn.clicked.connect(self._on_unload_clicked)
        self.unload_btn.setEnabled(False)
        btn_row.addWidget(self.unload_btn)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self._refresh_models)
        btn_row.addWidget(self.refresh_btn)
        model_layout.addLayout(btn_row)

        layout.addWidget(model_group)

        settings_group = QGroupBox("Settings")
        settings_layout = QFormLayout(settings_group)

        self.gpu_layers_spin = QSpinBox()
        self.gpu_layers_spin.setRange(-1, 200)
        self.gpu_layers_spin.setValue(-1)
        self.gpu_layers_spin.setToolTip("-1 = All GPU, 0 = CPU only")
        settings_layout.addRow("GPU Layers:", self.gpu_layers_spin)

        self.ctx_combo = QComboBox()
        self.ctx_combo.addItems(["2048", "4096", "8192", "16384"])
        self.ctx_combo.setCurrentText("4096")
        settings_layout.addRow("Context:", self.ctx_combo)

        self.temp_slider = QSlider(Qt.Horizontal)
        self.temp_slider.setRange(0, 20)
        self.temp_slider.setValue(7)
        self.temp_label = QLabel("0.7")
        temp_row = QHBoxLayout()
        temp_row.addWidget(self.temp_slider)
        temp_row.addWidget(self.temp_label)
        self.temp_slider.valueChanged.connect(lambda v: self.temp_label.setText(f"{v/10:.1f}"))
        settings_layout.addRow("Temperature:", temp_row)

        self.max_tokens_spin = QSpinBox()
        self.max_tokens_spin.setRange(32, 8192)
        self.max_tokens_spin.setValue(512)
        settings_layout.addRow("Max Tokens:", self.max_tokens_spin)

        self.autoload_cb = QCheckBox("Auto-load last model on startup")
        self.autoload_cb.setChecked(engine._auto_load)
        self.autoload_cb.toggled.connect(self._on_autoload_toggled)
        settings_layout.addRow(self.autoload_cb)

        layout.addWidget(settings_group)

        gpu_group = QGroupBox("GPU")
        gpu_layout = QVBoxLayout(gpu_group)

        self.gpu_name_label = QLabel("Detecting...")
        self.gpu_name_label.setStyleSheet("color:#00ff88;font-weight:bold;")
        gpu_layout.addWidget(self.gpu_name_label)

        self.gpu_bar = QProgressBar()
        self.gpu_bar.setRange(0, 100)
        self.gpu_bar.setValue(0)
        self.gpu_bar.setTextVisible(True)
        gpu_layout.addWidget(self.gpu_bar)

        self.gpu_detail_label = QLabel("")
        self.gpu_detail_label.setStyleSheet("color:#888;font-size:11px;")
        gpu_layout.addWidget(self.gpu_detail_label)

        layout.addWidget(gpu_group)

        perf_group = QGroupBox("Performance")
        perf_layout = QFormLayout(perf_group)
        self.perf_reqs = QLabel("0")
        self.perf_tokens = QLabel("0")
        self.perf_uptime = QLabel("0s")
        self.perf_reqs.setStyleSheet("color:#00ccff;font-weight:bold;")
        self.perf_tokens.setStyleSheet("color:#00ccff;font-weight:bold;")
        self.perf_uptime.setStyleSheet("color:#00ccff;font-weight:bold;")
        perf_layout.addRow("Requests:", self.perf_reqs)
        perf_layout.addRow("Tokens:", self.perf_tokens)
        perf_layout.addRow("Uptime:", self.perf_uptime)
        layout.addWidget(perf_group)

        layout.addStretch()
        return panel

    def _build_right_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        status_row = QHBoxLayout()
        status_row.setContentsMargins(12, 8, 12, 4)
        self.model_status_label = QLabel("No model loaded")
        self.model_status_label.setStyleSheet("color:#ff8844;font-size:13px;font-weight:bold;")
        status_row.addWidget(self.model_status_label)
        status_row.addStretch()
        self.api_status_label = QLabel("API: starting...")
        self.api_status_label.setStyleSheet("color:#666;font-size:11px;")
        status_row.addWidget(self.api_status_label)
        layout.addLayout(status_row)

        self.chat_display = QTextEdit()
        self.chat_display.setObjectName("chatDisplay")
        self.chat_display.setReadOnly(True)
        self.chat_display.setStyleSheet("background-color:#0a0a0f;border:none;font-size:14px;padding:16px;")
        layout.addWidget(self.chat_display, 1)

        input_row = QHBoxLayout()
        input_row.setContentsMargins(12, 8, 12, 12)

        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText("Type a message...")
        self.chat_input.returnPressed.connect(self._on_send)
        input_row.addWidget(self.chat_input, 1)

        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("sendBtn")
        self.send_btn.clicked.connect(self._on_send)
        self.send_btn.setEnabled(False)
        input_row.addWidget(self.send_btn)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self._on_clear_chat)
        input_row.addWidget(self.clear_btn)

        layout.addLayout(input_row)
        return panel

    def _init_tray(self):
        try:
            pixmap = QPixmap(32, 32)
            pixmap.fill(QColor(0, 255, 136))
            painter = QPainter(pixmap)
            painter.setPen(QColor(10, 10, 15))
            painter.setFont(QFont("Arial", 18, QFont.Bold))
            painter.drawText(pixmap.rect(), Qt.AlignCenter, "S")
            painter.end()
            icon = QIcon(pixmap)

            tray_menu = QMenu()
            show_action = tray_menu.addAction("Show")
            show_action.triggered.connect(self.show)
            quit_action = tray_menu.addAction("Quit")
            quit_action.triggered.connect(self._on_quit)

            self._tray = QSystemTrayIcon()
            self._tray.setIcon(icon)
            self._tray.setContextMenu(tray_menu)
            self._tray.activated.connect(lambda reason: self.show() if reason == QSystemTrayIcon.DoubleClick else None)
            self._tray.setToolTip("STW-LLM Desktop")
            self._tray.show()
        except Exception:
            self._tray = None

    def _start_api_server(self):
        def _run():
            try:
                server = HTTPServer(("0.0.0.0", 8080), APIHandler)
                self._api_server = server
                logger.info("[API] Server started on port 8080")
                server.serve_forever()
            except Exception as e:
                logger.error(f"[API] Server failed: {e}")

        self._api_server = None
        t = threading.Thread(target=_run, daemon=True)
        t.start()
        self.api_status_label.setText("API: http://localhost:8080")
        self.api_status_label.setStyleSheet("color:#00ff88;font-size:11px;")

    def _start_timers(self):
        self._gpu_timer = QTimer()
        self._gpu_timer.timeout.connect(self._update_gpu)
        self._gpu_timer.start(3000)

        self._perf_timer = QTimer()
        self._perf_timer.timeout.connect(self._update_perf)
        self._perf_timer.start(5000)

        self._refresh_models()

    def _refresh_models(self):
        self.model_list.clear()
        models = engine.list_models()
        for m in models:
            type_tag = "[GGUF]" if m.get("model_type") == "gguf" else "[HF]"
            arch_tag = f" ({m.get('arch', '')})" if m.get("arch") else ""
            loaded_tag = "[LOADED] " if m["loaded"] else ""
            label = f"{loaded_tag}{type_tag} {m['name']}{arch_tag}  ({m['size_mb']} MB)"
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, m)
            if m["loaded"]:
                item.setForeground(QColor("#00ff88"))
                self.model_list.setCurrentItem(item)
            self.model_list.addItem(item)

    def _on_model_selected(self, current, previous):
        if current:
            self.load_btn.setEnabled(True)
        else:
            self.load_btn.setEnabled(False)

    def _on_load_clicked(self):
        item = self.model_list.currentItem()
        if not item:
            return
        m = item.data(Qt.UserRole)
        if not m:
            return
        n_gpu = self.gpu_layers_spin.value()
        n_ctx = int(self.ctx_combo.currentText())
        self._do_load_model(m["path"], n_gpu, n_ctx)

    def _do_load_model(self, path, n_gpu, n_ctx):
        self.load_btn.setEnabled(False)
        self.load_btn.setText("Loading...")
        self.model_status_label.setText(f"Loading model...")
        self.model_status_label.setStyleSheet("color:#8888ff;font-size:13px;font-weight:bold;")

        def on_done(result):
            QTimer.singleShot(0, lambda: self._on_model_loaded(result))

        engine.load_model_async(path, n_gpu, n_ctx, callback=on_done)

    def _on_model_loaded(self, result):
        if result and result.get("success"):
            mtype = result.get("type", engine.model_type)
            type_label = "GGUF" if mtype == "gguf" else "Transformers"
            gpu_info = f" GPU: {engine.n_gpu_layers}" if mtype == "gguf" else ""
            self.model_status_label.setText(f"Model: {engine.model_name} ({type_label}{gpu_info})")
            self.model_status_label.setStyleSheet("color:#00ff88;font-size:13px;font-weight:bold;")
            self.send_btn.setEnabled(True)
            self.unload_btn.setEnabled(True)
            self._refresh_models()
            self.statusBar().showMessage(f"Model loaded: {engine.model_name} ({type_label})")
        else:
            err = result.get("error", "Unknown error") if result else "Unknown error"
            self.model_status_label.setText(f"Load failed: {err[:50]}")
            self.model_status_label.setStyleSheet("color:#ff4444;font-size:13px;font-weight:bold;")
            self.load_btn.setEnabled(True)
            self.statusBar().showMessage(f"Load failed: {err}")

        self.load_btn.setText("Load Model")

    def _on_unload_clicked(self):
        engine.unload_model()
        self.model_status_label.setText("No model loaded")
        self.model_status_label.setStyleSheet("color:#ff8844;font-size:13px;font-weight:bold;")
        self.send_btn.setEnabled(False)
        self.unload_btn.setEnabled(False)
        self._refresh_models()
        self.statusBar().showMessage("Model unloaded")

    def _on_autoload_toggled(self, checked):
        engine.set_auto_load(checked)

    def _on_send(self):
        text = self.chat_input.text().strip()
        if not text or self._chat_busy:
            return

        if not engine.loaded:
            self._append_chat("System", "No model loaded. Please load a model first.", "#ff8844")
            return

        self._chat_busy = True
        self.chat_input.clear()
        self.send_btn.setEnabled(False)

        self._append_chat("You", text, "#00ccff")
        engine.add_to_history("user", text)

        self._stream_placeholder = self.chat_display.toHtml()
        self._stream_text = ""
        self._append_chat("AI", "▌", "#00ff88", stream=True)

        def _stream():
            messages = list(engine.chat_history)
            temp = self.temp_slider.value() / 10.0
            max_tok = self.max_tokens_spin.value()

            t_start = time.time()
            token_count = 0

            for chunk in engine.chat_stream(messages, max_tok, temp):
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    self._stream_text += content
                    token_count += 1
                    QTimer.singleShot(0, lambda t=self._stream_text: self._update_stream(t))

            t_end = time.time()
            elapsed = round(t_end - t_start, 2)
            tps = round(token_count / max(t_end - t_start, 0.001), 1)

            engine.add_to_history("assistant", self._stream_text)
            engine.total_requests += 1
            engine.total_tokens += token_count

            QTimer.singleShot(0, lambda: self._finalize_stream(self._stream_text, tps, elapsed))

        self._stream_thread = threading.Thread(target=_stream, daemon=True)
        self._stream_thread.start()

    def _append_chat(self, role, text, color="#e0e0e0", stream=False):
        cursor = self.chat_display.textCursor()
        cursor.movePosition(cursor.End)

        fmt = cursor.charFormat()
        if role == "You":
            fmt.setForeground(QColor("#888"))
            cursor.insertText(f"\n{role}:\n", fmt)
            fmt.setForeground(QColor(color))
            cursor.insertText(f"{text}\n", fmt)
        elif role == "System":
            fmt.setForeground(QColor(color))
            cursor.insertText(f"\n{text}\n", fmt)
        else:
            fmt.setForeground(QColor("#888"))
            cursor.insertText(f"\n{role}:\n", fmt)
            fmt.setForeground(QColor(color))
            self._ai_start_pos = cursor.position()
            cursor.insertText(f"{text}", fmt)

        self.chat_display.setTextCursor(cursor)
        self.chat_display.ensureCursorVisible()

    def _update_stream(self, text):
        cursor = self.chat_display.textCursor()
        cursor.setPosition(self._ai_start_pos)
        cursor.movePosition(cursor.End, cursor.KeepAnchor)
        cursor.removeSelectedText()

        fmt = cursor.charFormat()
        fmt.setForeground(QColor("#00ff88"))
        cursor.insertText(text + "▌", fmt)
        self.chat_display.setTextCursor(cursor)
        self.chat_display.ensureCursorVisible()

    def _finalize_stream(self, text, tps, elapsed):
        cursor = self.chat_display.textCursor()
        cursor.setPosition(self._ai_start_pos)
        cursor.movePosition(cursor.End, cursor.KeepAnchor)
        cursor.removeSelectedText()

        fmt = cursor.charFormat()
        fmt.setForeground(QColor("#e0e0e0"))
        cursor.insertText(text, fmt)

        fmt.setForeground(QColor("#555"))
        fmt.setFontPointSize(9)
        perf_text = f"\n  [{tps} tok/s | {elapsed}s]"
        cursor.insertText(perf_text, fmt)

        self.chat_display.setTextCursor(cursor)
        self.chat_display.ensureCursorVisible()

        self._chat_busy = False
        self.send_btn.setEnabled(engine.loaded)

    def _on_clear_chat(self):
        engine.clear_history()
        self.chat_display.clear()
        self._append_chat("System", "Chat cleared.", "#666")

    def _update_gpu(self):
        engine.refresh_gpu_info()
        gpu = engine.gpu_info
        if gpu["available"]:
            used = gpu["vram_total_gb"] - gpu["vram_free_gb"]
            pct = int(used / gpu["vram_total_gb"] * 100)
            self.gpu_name_label.setText(gpu["name"])
            self.gpu_bar.setValue(pct)
            self.gpu_bar.setFormat(f"{used:.1f}GB / {gpu['vram_total_gb']:.1f}GB")
            if pct < 50:
                self.gpu_bar.setStyleSheet("QProgressBar::chunk{background:#00ff88;border-radius:3px;}")
            elif pct < 80:
                self.gpu_bar.setStyleSheet("QProgressBar::chunk{background:#ffaa00;border-radius:3px;}")
            else:
                self.gpu_bar.setStyleSheet("QProgressBar::chunk{background:#ff4444;border-radius:3px;}")
            self.gpu_detail_label.setText(f"Free: {gpu['vram_free_gb']:.1f}GB")
        else:
            self.gpu_name_label.setText("No GPU (CPU mode)")
            self.gpu_name_label.setStyleSheet("color:#ff8844;font-weight:bold;")
            self.gpu_bar.setValue(0)
            self.gpu_bar.setFormat("N/A")
            self.gpu_detail_label.setText("")

    def _update_perf(self):
        self.perf_reqs.setText(str(engine.total_requests))
        self.perf_tokens.setText(str(engine.total_tokens))
        s = int(time.time() - engine.start_time)
        if s > 3600:
            self.perf_uptime.setText(f"{s//3600}h {s%3600//60}m")
        elif s > 60:
            self.perf_uptime.setText(f"{s//60}m")
        else:
            self.perf_uptime.setText(f"{s}s")

    def closeEvent(self, event):
        if self._tray:
            event.ignore()
            self.hide()
            self._tray.showMessage("STW-LLM", "Running in background. Double-click tray icon to show.")
        else:
            self._on_quit()

    def _on_quit(self):
        if self._api_server:
            self._api_server.shutdown()
        if self._tray:
            self._tray.hide()
        QApplication.quit()


def main():
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    window = STWLLMDesktop()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
