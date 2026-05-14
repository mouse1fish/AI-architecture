"""
STW-TA 2.0 主入口
整合六层架构，提供统一的Web服务
"""

import os
import sys
import json
import time
import logging
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qs

BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
if getattr(sys, 'frozen', False):
    BASE_DIR = Path(os.path.dirname(sys.executable))
    RESOURCE_DIR = Path(sys._MEIPASS)
else:
    RESOURCE_DIR = BASE_DIR
for d in ["logs", "memory_hot", "memory_warm", "memory_cold", "memory_archive", "memory_gaussian", "semantic_index", "temp", "config", "cache", "memory_3d_models"]:
    try:
        (BASE_DIR / d).mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

log_file = str(BASE_DIR / "logs" / "stw_ta_v2.log")
try:
    log_handler = logging.FileHandler(log_file, encoding="utf-8")
except Exception:
    log_handler = logging.StreamHandler()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[log_handler, logging.StreamHandler()],
)
logger = logging.getLogger("STW-TA")

from stw_ta_v2.layer1_base import STWTABaseLayer
from stw_ta_v2.layer2_memory import HierarchicalMemoryStore
from stw_ta_v2.layer3_mini_thoughts import MiniThoughtFactory
from stw_ta_v2.layer4_scheduler import BionicScheduler
from stw_ta_v2.layer5_main_thought import MainThought, UnifiedSemanticSpace, SurvivalEvolutionDriver


class STWTA2:
    def __init__(self):
        logger.info("=" * 50)
        logger.info("STW-TA 2.0 Initializing...")
        logger.info("=" * 50)

        self.base = STWTABaseLayer()
        logger.info(f"[L1] Base layer: device={self.base.hardware.get_device()} precision={self.base.hardware.get_precision_level()}")

        storage_paths = {
            "hot": self.base.storage.get_path("hot"),
            "warm": self.base.storage.get_path("warm"),
            "cold": self.base.storage.get_path("cold"),
            "archive": self.base.storage.get_path("archive"),
            "semantic_index": self.base.storage.get_path("semantic_index"),
        }
        self.memory = HierarchicalMemoryStore(storage_paths)
        logger.info(f"[L2] Memory store initialized")

        self.llm = None
        self.tokenizer = None
        self._llm_mode = "none"
        self._llm_ready = False
        self._llm_loading = False
        self._api_base = "http://localhost:8080/v1"
        self._api_key = "sk-local"
        self._api_model = "local"
        self._builtin_llm = None
        self._builtin_llm_name = ""
        self._builtin_llm_loading = False

        self.mini_thoughts = MiniThoughtFactory.create_all(
            llm=self.llm,
            tokenizer=self.tokenizer,
            memory_store=self.memory,
            mcp_registry=self.base.mcp_registry,
        )
        logger.info(f"[L3] Mini-thoughts: {list(self.mini_thoughts.keys())}")

        self.scheduler = BionicScheduler(
            self.mini_thoughts,
            max_workers=self.base.hardware.get_optimal_workers(),
        )
        self.scheduler.start()
        logger.info(f"[L4] Scheduler started with {self.base.hardware.get_optimal_workers()} workers")

        self.umss = UnifiedSemanticSpace()
        logger.info(f"[UMSS] Unified Semantic Space initialized (dim={UnifiedSemanticSpace.DIMENSION})")

        self.main_thought = MainThought(
            mini_thoughts=self.mini_thoughts,
            scheduler=self.scheduler,
            memory_store=self.memory,
            umss=self.umss,
            llm=self.llm,
            tokenizer=self.tokenizer,
        )
        logger.info(f"[L5] Main thought initialized")

        self.evolution = SurvivalEvolutionDriver(self.main_thought, heartbeat_interval=300)
        self.evolution.start()
        logger.info(f"[Evolution] Survival driver started")

        threading.Thread(target=self._init_llm_background, daemon=True).start()

        logger.info("=" * 50)
        logger.info("STW-TA 2.0 Ready! (LLM loading in background)")
        logger.info("=" * 50)

    def _init_llm_background(self):
        self._llm_loading = True
        try:
            self._init_llm_api({"api_base": "http://localhost:8080/v1", "api_key": "sk-local", "api_model": "local"})
            logger.info("[LLM] Trying STW-LLM Server API (http://localhost:8080)")
            self._check_llm_server()
        except Exception as e:
            logger.error(f"[LLM] API init failed: {e}")
        try:
            self._init_builtin_llm()
        except Exception as e:
            logger.error(f"[LLM] Builtin engine init failed: {e}")
        finally:
            self._llm_loading = False

    def _init_builtin_llm(self):
        models_dir = BASE_DIR / "gguf_models"
        config_file = BASE_DIR / "config" / "llm_server_config.json"
        models_dir.mkdir(parents=True, exist_ok=True)

        model_path = None
        if config_file.exists():
            try:
                with open(config_file, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                mp = cfg.get("last_model_path", "")
                if mp and Path(mp).exists():
                    model_path = mp
            except Exception:
                pass

        if not model_path:
            for f in sorted(models_dir.iterdir()):
                if f.suffix == ".gguf":
                    model_path = str(f)
                    break

        if not model_path:
            logger.info("[LLM-Builtin] No GGUF model found, builtin engine disabled")
            return

        self._builtin_llm_loading = True

        def _load():
            try:
                from llama_cpp import Llama
                logger.info(f"[LLM-Builtin] Loading: {model_path}")
                self._builtin_llm = Llama(
                    model_path=model_path,
                    n_ctx=4096,
                    n_gpu_layers=-1,
                    verbose=False,
                    chat_format="chatml",
                )
                self._builtin_llm_name = Path(model_path).stem
                self._builtin_llm_loading = False
                if not self._llm_ready:
                    self._llm_mode = "builtin"
                    self._llm_ready = True
                logger.info(f"[LLM-Builtin] Loaded: {self._builtin_llm_name}")
            except Exception as e:
                self._builtin_llm_loading = False
                logger.error(f"[LLM-Builtin] Load failed: {e}")

        threading.Thread(target=_load, daemon=True).start()

    def _check_llm_server(self):
        def _poll():
            while not self._llm_ready:
                try:
                    import urllib.request
                    req = urllib.request.Request("http://localhost:8080/api/status")
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    if data.get("loaded"):
                        self._llm_ready = True
                        self._llm_mode = "api"
                        logger.info(f"[LLM] STW-LLM Server ready, model={data.get('model_name','?')}")
                        break
                    elif data.get("loading"):
                        logger.info("[LLM] STW-LLM Server is loading model...")
                    else:
                        logger.info("[LLM] STW-LLM Server running, no model loaded yet")
                        break
                except Exception:
                    logger.info("[LLM] STW-LLM Server not reachable, will retry on chat")
                    break
                time.sleep(3)
        threading.Thread(target=_poll, daemon=True).start()

    def _init_llm_api(self, config: dict):
        self._api_base = config.get("api_base", "http://localhost:8080/v1")
        self._api_key = config.get("api_key", "sk-local")
        self._api_model = config.get("api_model", "local")
        self.llm = None
        self.tokenizer = None
        self._llm_mode = "api"
        self._llm_ready = True
        self._update_thoughts_llm()
        logger.info(f"[LLM] API mode: base={self._api_base}, model={self._api_model}")

    def _update_thoughts_llm(self):
        if "language" in self.mini_thoughts:
            self.mini_thoughts["language"].llm = self.llm
            self.mini_thoughts["language"].tokenizer = self.tokenizer
        self.main_thought.llm = self.llm
        self.main_thought.tokenizer = self.tokenizer

    def _generate_response(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7) -> str:
        return self._generate_api(prompt, max_tokens, temperature)

    def _generate_api(self, prompt: str, max_tokens: int, temperature: float) -> str:
        if self._builtin_llm is not None:
            try:
                messages = [{"role": "user", "content": prompt}]
                result = self._builtin_llm.create_chat_completion(
                    messages=messages, max_tokens=max_tokens,
                    temperature=temperature, top_p=0.9, stream=False,
                )
                return result["choices"][0]["message"]["content"].strip()
            except Exception as e:
                logger.error(f"[LLM-Builtin] Generation failed: {e}")

        try:
            import urllib.request
            payload = json.dumps({
                "model": self._api_model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{self._api_base}/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.error(f"[LLM] API generation failed: {e}")
            if self._builtin_llm_loading:
                return "[模型正在加载中，请稍后再试...]"
            return f"[API错误] {e}"

    def chat(self, text: str, image_data: str = None) -> str:
        context = self._build_chat_context(text, image_data)

        result = self.main_thought.process_input(text, image_data)
        response = result.get("response", "")

        if not response or len(response.strip()) < 5:
            logger.info("[Chat] Main thought produced no response, using LLM directly")
            prompt = self._build_llm_prompt(text, context)
            response = self._generate_response(prompt)

        if result.get("model_data"):
            self._save_3d_model(text, result["model_data"])

        self._save_chat_memory(text, response)

        return response

    def _build_chat_context(self, text: str, image_data: str = None) -> List[Dict]:
        context = []
        try:
            recent = self.memory.search(text, limit=5)
            for mem in recent:
                content = mem.content
                if content.startswith("User: "):
                    context.append({"role": "user", "content": content[6:]})
                elif content.startswith("AI: "):
                    context.append({"role": "assistant", "content": content[4:]})
        except Exception:
            pass
        return context

    def _build_llm_prompt(self, text: str, context: List[Dict] = None) -> str:
        system_prompt = "你是STW-TA 2.0，一个具有仿生认知架构的智能助手。你可以进行多模态理解、3D建模和深度推理。请简洁回答。"
        parts = [f"<|im_start|>system\n{system_prompt}<|im_end|>"]
        if context:
            for msg in context[-6:]:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        parts.append(f"<|im_start|>user\n{text}<|im_end|>")
        parts.append("<|im_start|>assistant\n<think/>\n\n")
        return "\n".join(parts)

    def _save_chat_memory(self, user_input: str, response: str):
        try:
            self.memory.add(
                content=f"User: {user_input[:200]}",
                modality="text",
                tags=["chat"],
                weight=0.3,
            )
            self.memory.add(
                content=f"AI: {response[:200]}",
                modality="text",
                tags=["chat"],
                weight=0.2,
            )
        except Exception as e:
            logger.warning(f"[Chat] Failed to save memory: {e}")

    def _save_3d_model(self, name: str, model_data: Dict):
        try:
            model_id = f"ls3d_{int(time.time()*1000)}"
            model_record = {
                "model_unique_id": model_id,
                "model_name": name[:30],
                "logic_content": name,
                "weight": 0.5,
                "objects": model_data.get("objects", []),
                "model_type": model_data.get("model_type", "composite"),
                "precision_level": model_data.get("precision_level", 0),
                "created_at": datetime.now().isoformat(),
            }
            models_path = BASE_DIR / "memory_3d_models"
            models_path.mkdir(parents=True, exist_ok=True)
            index_path = models_path / "models_index.json"
            index = {}
            if index_path.exists():
                with open(index_path, "r", encoding="utf-8") as f:
                    index = json.load(f)
            index[model_id] = model_record
            with open(index_path, "w", encoding="utf-8") as f:
                json.dump(index, f, ensure_ascii=False, indent=2)
            logger.info(f"[3D] Saved model: {model_id}")
        except Exception as e:
            logger.error(f"[3D] Failed to save model: {e}")

    def get_status(self) -> Dict:
        return {
            "version": "2.0",
            "system_info": self.base.get_system_info(),
            "memory_stats": self.memory.get_stats(),
            "scheduler_stats": self.scheduler.get_stats(),
            "evolution_status": self.evolution.get_status(),
            "mini_thoughts": {k: v.get_info() for k, v in self.mini_thoughts.items()},
            "safety_rules": self.evolution.get_safety_rules(),
            "llm_status": {
                "mode": self._llm_mode,
                "ready": self._llm_ready,
                "loading": self._llm_loading,
                "builtin_loaded": self._builtin_llm is not None,
                "builtin_model": self._builtin_llm_name,
                "builtin_loading": self._builtin_llm_loading,
            },
            "timestamp": datetime.now().isoformat(),
        }

    def get_3d_world(self) -> Dict:
        models_path = BASE_DIR / "memory_3d_models"
        index_path = models_path / "models_index.json"
        all_objects = []
        models_info = []
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                index = json.load(f)
            cols = max(1, int(len(index) ** 0.5))
            spacing = 5
            for i, (mid, m) in enumerate(index.items()):
                row = i // cols
                col = i % cols
                offset_x = (col - (cols - 1) / 2) * spacing
                offset_z = (row - (int(len(index) / cols) - 1) / 2) * spacing
                objects = m.get("objects", [])
                for obj in objects:
                    world_obj = dict(obj)
                    if "position" in world_obj:
                        world_obj["position"] = [
                            world_obj["position"][0] + offset_x,
                            world_obj["position"][1],
                            world_obj["position"][2] + offset_z,
                        ]
                    world_obj["model_id"] = mid
                    world_obj["model_name"] = m.get("model_name", mid)
                    all_objects.append(world_obj)
                models_info.append({
                    "id": mid,
                    "name": m.get("model_name", mid),
                    "objects_count": len(objects),
                    "offset": [offset_x, 0, offset_z],
                    "created_at": m.get("created_at", ""),
                })
        return {
            "success": True,
            "world": {
                "objects": all_objects,
                "ground": {"type": "plane", "color": "#1a2a1a", "scale": [40, 1, 40], "position": [0, -0.01, 0]},
                "models": models_info,
            },
            "total_objects": len(all_objects),
            "total_models": len(models_info),
        }


brain_v2 = None


class RequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, data, code=200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _send_html(self, html: str):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(html.encode("utf-8"))

    def _read_json(self):
        length = int(self.headers.get("Content-Length", 0))
        if length:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        return {}

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path == "/" or self.path == "/chat":
            self._serve_html()
        elif self.path == "/3d" or self.path == "/3d/":
            self._serve_3d_viewer()
        elif self.path == "/status":
            self._serve_status_page()
        elif self.path == "/api/status":
            self._send_json(brain_v2.get_status() if brain_v2 else {"error": "not initialized"})
        elif self.path == "/api/3d/models":
            self._get_3d_models()
        elif self.path == "/api/3d/world":
            self._send_json(brain_v2.get_3d_world() if brain_v2 else {"error": "not initialized"})
        elif self.path == "/api/3d/gaussian-world":
            self._get_gaussian_world()
        elif self.path.startswith("/api/3d/gaussian-lod/"):
            model_id = self.path.replace("/api/3d/gaussian-lod/", "")
            self._get_gaussian_lod(model_id)
        elif self.path.startswith("/api/3d/scene/"):
            model_id = self.path.replace("/api/3d/scene/", "")
            self._get_3d_scene(model_id)
        elif self.path == "/api/memory/stats":
            self._send_json(brain_v2.memory.get_stats() if brain_v2 else {})
        elif self.path == "/api/system/info":
            self._send_json(brain_v2.base.get_system_info() if brain_v2 else {})
        elif self.path == "/api/llm/status":
            if brain_v2:
                self._send_json({
                    "mode": brain_v2._llm_mode,
                    "ready": brain_v2._llm_ready,
                    "loading": brain_v2._llm_loading,
                    "builtin_loaded": brain_v2._builtin_llm is not None,
                    "builtin_model": brain_v2._builtin_llm_name,
                    "builtin_loading": brain_v2._builtin_llm_loading,
                })
            else:
                self._send_json({"mode": "none", "ready": False, "loading": False})
        elif self.path == "/api/shutdown":
            self._do_shutdown()
        else:
            self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        if self.path == "/api/chat":
            self._handle_chat()
        elif self.path == "/api/3d/create":
            self._handle_3d_create()
        elif self.path == "/api/3d/gaussian-generate":
            self._handle_gaussian_generate()
        elif self.path == "/api/3d/update":
            data = self._read_json()
            self._send_json({"success": True, "message": "Model updated"})
        elif self.path == "/api/3d/delete":
            data = self._read_json()
            model_id = data.get("model_id", "")
            models_path = BASE_DIR / "memory_3d_models"
            index_path = models_path / "models_index.json"
            if index_path.exists():
                with open(index_path, "r", encoding="utf-8") as f:
                    index = json.load(f)
                if model_id in index:
                    del index[model_id]
                    with open(index_path, "w", encoding="utf-8") as f:
                        json.dump(index, f, ensure_ascii=False, indent=2)
                    self._send_json({"success": True})
                else:
                    self._send_json({"error": "Model not found"}, 404)
            else:
                self._send_json({"error": "Index not found"}, 404)
        else:
            self._send_json({"error": "Not found"}, 404)

    def _handle_chat(self):
        data = self._read_json()
        text = data.get("text", "")
        image_data = data.get("image", None)
        if not text:
            self._send_json({"error": "No text provided"}, 400)
            return
        if not brain_v2:
            self._send_json({"error": "Brain not ready"}, 400)
            return

        if brain_v2._llm_loading:
            self._send_json({
                "response": "⏳ AI模型正在加载中，请稍等1-2分钟后再试...",
                "status": brain_v2.get_status(),
            })
            return

        if not brain_v2._llm_ready:
            self._send_json({
                "response": "⚠️ AI模型未就绪，正在尝试使用备用方式回复...",
                "status": brain_v2.get_status(),
            })
            return

        result = [None]
        error = [None]

        def wrapper():
            try:
                result[0] = brain_v2.chat(text, image_data)
            except Exception as e:
                error[0] = str(e)

        t = threading.Thread(target=wrapper)
        t.start()
        t.join(timeout=120)

        if t.is_alive():
            self._send_json({
                "response": "[处理超时] AI正在思考中，请稍后再试...",
                "status": brain_v2.get_status(),
            })
        elif error[0]:
            self._send_json({
                "response": f"[错误] {error[0]}",
                "status": brain_v2.get_status(),
            })
        else:
            self._send_json({
                "response": result[0] or "处理完成",
                "status": brain_v2.get_status(),
            })

    def _handle_3d_create(self):
        data = self._read_json()
        if not brain_v2:
            self._send_json({"error": "Brain not ready"}, 400)
            return
        name = data.get("name", "未命名模型")
        logic_content = data.get("logic_content", name)
        weight = data.get("weight", 0.5)
        result = brain_v2.mini_thoughts["ls3d_gaussian"].execute({
            "action": "create_3d_model",
            "semantic_content": logic_content,
            "precision_level": data.get("precision_level", 0),
        })
        if result.get("success") and result.get("data"):
            brain_v2._save_3d_model(name, result["data"])
        self._send_json(result)

    def _find_resource(self, filename):
        for d in [RESOURCE_DIR, BASE_DIR]:
            p = d / filename
            if p.exists():
                return p
        return None

    def _serve_status_page(self):
        status_path = self._find_resource("status.html")
        if status_path:
            with open(status_path, "r", encoding="utf-8") as f:
                html = f.read()
            self._send_html(html)
        else:
            self._send_json(brain_v2.get_status() if brain_v2 else {"error": "not initialized"})

    def _serve_html(self):
        html_path = self._find_resource("chat_v2.html")
        if not html_path:
            html_path = self._find_resource("index.html")
        if html_path:
            with open(html_path, "r", encoding="utf-8") as f:
                html = f.read()
            self._send_html(html)
        else:
            self._send_json({"message": "STW-TA 2.0 is running. Access /3d for 3D viewer."})

    def _serve_3d_viewer(self):
        viewer_path = self._find_resource("3d_viewer.html")
        if viewer_path:
            with open(viewer_path, "r", encoding="utf-8") as f:
                html = f.read()
            self._send_html(html)
        else:
            self._send_json({"error": "3D viewer not found"}, 404)

    def _get_3d_models(self):
        models_path = BASE_DIR / "memory_3d_models"
        index_path = models_path / "models_index.json"
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                index = json.load(f)
            models = []
            for mid, m in index.items():
                models.append({
                    "id": mid,
                    "name": m.get("model_name", mid),
                    "weight": m.get("weight", 0.5),
                    "objects_count": len(m.get("objects", [])),
                    "created_at": m.get("created_at", ""),
                    "model_type": m.get("model_type", "composite"),
                })
            self._send_json({"success": True, "models": models})
        else:
            self._send_json({"success": True, "models": []})

    def _get_3d_scene(self, model_id: str):
        models_path = BASE_DIR / "memory_3d_models"
        index_path = models_path / "models_index.json"
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                index = json.load(f)
            if model_id in index:
                model = index[model_id]
                self._send_json({
                    "success": True,
                    "scene": {
                        "objects": model.get("objects", []),
                        "metadata": model,
                    }
                })
            else:
                self._send_json({"error": "Model not found"}, 404)
        else:
            self._send_json({"error": "Index not found"}, 404)

    def _get_gaussian_world(self):
        if not brain_v2:
            self._send_json({"error": "not initialized"}, 400)
            return
        models_path = BASE_DIR / "memory_3d_models"
        index_path = models_path / "models_index.json"
        all_gaussians = []
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                index = json.load(f)
            for mid, m in index.items():
                objects = m.get("objects", [])
                if objects:
                    result = brain_v2.mini_thoughts["ls3d_gaussian"].execute({
                        "action": "gaussian_splat_generation",
                        "semantic_content": m.get("model_name", mid),
                        "precision_level": 2,
                    })
                    if result.get("success") and result.get("data"):
                        all_gaussians.extend(result["data"].get("gaussian_points", []))
        self._send_json({
            "success": True,
            "gaussians": all_gaussians,
            "total_count": len(all_gaussians),
            "render_mode": "gaussian_splat",
        })

    def _get_gaussian_lod(self, model_id: str):
        if not brain_v2:
            self._send_json({"error": "not initialized"}, 400)
            return
        models_path = BASE_DIR / "memory_3d_models"
        index_path = models_path / "models_index.json"
        if not index_path.exists():
            self._send_json({"error": "Index not found"}, 404)
            return
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        if model_id not in index:
            self._send_json({"error": "Model not found"}, 404)
            return
        model = index[model_id]
        objects = model.get("objects", [])
        if not objects:
            self._send_json({"error": "No objects in model"}, 400)
            return
        result = brain_v2.mini_thoughts["ls3d_gaussian"].execute({
            "action": "generate_lod_gaussians",
            "objects": objects,
        })
        self._send_json(result)

    def _handle_gaussian_generate(self):
        data = self._read_json()
        if not brain_v2:
            self._send_json({"error": "Brain not ready"}, 400)
            return
        content = data.get("semantic_content", "")
        precision = data.get("precision_level", 2)
        result = brain_v2.mini_thoughts["ls3d_gaussian"].execute({
            "action": "generate_lod_gaussians",
            "semantic_content": content,
        })
        self._send_json(result)

    def _do_shutdown(self):
        self._send_json({"message": "STW-TA 2.0 shutting down..."})
        threading.Thread(target=self._shutdown_server, daemon=True).start()

    def _shutdown_server(self):
        time.sleep(0.5)
        if brain_v2:
            try:
                brain_v2.scheduler.stop()
                brain_v2.evolution.stop()
            except Exception:
                pass
        os._exit(0)

    def log_message(self, format, *args):
        pass


def cleanup_port(port: int):
    import subprocess
    try:
        if sys.platform == "win32":
            result = subprocess.run(
                ['netstat', '-ano'], capture_output=True, text=True,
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


def main():
    global brain_v2

    print("=" * 60)
    print("  STW-TA 2.0 - 仿生认知架构")
    print("  多模态时空权重思维架构")
    print("=" * 60)

    brain_v2 = STWTA2()

    cleanup_port(8000)

    server = HTTPServer(("0.0.0.0", 8000), RequestHandler)
    print()
    print("=" * 60)
    print(f"  STW-TA 2.0 Running!")
    print(f"  Chat:  http://localhost:8000")
    print(f"  3D:    http://localhost:8000/3d")
    print(f"  Status:http://localhost:8000/status")
    print(f"  LLM在后台加载中，聊天功能可能需要等待...")
    print("=" * 60)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        brain_v2.scheduler.stop()
        brain_v2.evolution.stop()
        server.shutdown()


if __name__ == "__main__":
    main()
