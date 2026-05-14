"""
STW-TA 完整修复版 - Qwen3.5-2B 核心驱动
集成Windows-MCP、ai-search、mcp-chrome技能
"""

import json
import math
import random
import re
import threading
import time
import os
from datetime import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
from urllib.parse import parse_qs

import torch

try:
    from skills import SkillManager
    SKILLS_AVAILABLE = True
except ImportError:
    SKILLS_AVAILABLE = False

CONFIG = {
    "model_path": r"F:\trae--aidamoxing\大语言模型",
    "memory_path": "memory",
    "heartbeat_interval": 60,
    "max_history_len": 10,
    "max_seq_len": 2048,
    "device": "auto",
    "generation_config": {
        "max_new_tokens": 512,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 40,
        "repetition_penalty": 1.1,
        "do_sample": True,
    }
}

class ThoughtStream:
    def __init__(self):
        self.thoughts: List[Dict] = []
        self.max_thoughts = 50
        self.current_mood = "平静"

    def clear_current(self):
        self.thoughts = self.thoughts[-10:]

    def think(self, content: str, thought_type: str = "thinking"):
        self.thoughts.append({
            "time": datetime.now().isoformat(),
            "content": content,
            "type": thought_type
        })
        self.thoughts = self.thoughts[-self.max_thoughts:]
        print(f"[STW-TA] {thought_type}: {content}")

    def realize(self, content: str):
        self.think(content, "realize")

    def wonder(self, content: str):
        self.think(content, "wonder")

    def remember(self, content: str):
        self.think(content, "memory")

    def create(self, content: str):
        self.think(content, "create")

    def feel(self, mood: str, desc: str = ""):
        self.current_mood = mood
        self.think(f"mood: {mood} {desc}", "mood")

    def get_thoughts(self) -> List[Dict]:
        return self.thoughts

thought_stream = ThoughtStream()

class Memory:
    def __init__(self, memory_path: str):
        self.memory_path = memory_path
        self.items: List[Dict] = []
        self._load()

    def _load(self):
        os.makedirs(self.memory_path, exist_ok=True)
        memory_file = os.path.join(self.memory_path, "memory.json")
        if os.path.exists(memory_file):
            try:
                with open(memory_file, "r", encoding="utf-8") as f:
                    self.items = json.load(f)
                thought_stream.remember(f"loaded {len(self.items)} memories")
            except Exception as e:
                thought_stream.think(f"memory load failed: {e}", "error")
                self.items = []

    def _save(self):
        memory_file = os.path.join(self.memory_path, "memory.json")
        try:
            with open(memory_file, "w", encoding="utf-8") as f:
                json.dump(self.items, f, ensure_ascii=False, indent=2)
        except Exception as e:
            thought_stream.think(f"memory save failed: {e}", "error")

    def add(self, content: str, tags: List[str] = None, weight: float = 0.2):
        item = {
            "id": f"mem_{int(time.time()*1000)}",
            "content": content,
            "tags": tags or [],
            "weight": weight,
            "created_at": datetime.now().isoformat(),
            "access_count": 0,
        }
        self.items.append(item)
        self._save()
        return item

    def search(self, query: str, limit: int = 5) -> List[Dict]:
        results = []
        query_lower = query.lower()
        for item in self.items:
            score = 0.0
            if query_lower in item["content"].lower():
                score += 2.0
            for tag in item.get("tags", []):
                if query_lower in tag.lower():
                    score = max(score, 1.0)
            score += item.get("weight", 0)
            score += item.get("access_count", 0) * 0.1
            if score > 0:
                results.append((item, score))
        results.sort(key=lambda x: x[1], reverse=True)
        top_results = [r[0] for r in results[:limit]]
        for item in top_results:
            item["access_count"] += 1
        self._save()
        return top_results

    def build_memory_prompt(self, query: str) -> str:
        memories = self.search(query, limit=3)
        if not memories:
            return ""
        memory_text = "[Related Memories]\n"
        for i, mem in enumerate(memories):
            memory_text += f"{i+1}. {mem['content'][:100]}\n"
        return memory_text + "\n"

    def cleanup(self, threshold: float = -1.0) -> int:
        before_len = len(self.items)
        self.items = [item for item in self.items if item.get("weight", 0) > threshold]
        deleted = before_len - len(self.items)
        if deleted > 0:
            self._save()
        return deleted

    def decay(self, rate: float = 0.005):
        for item in self.items:
            item["weight"] = max(-1.0, item["weight"] - rate)
        self._save()

class LS3DBuilder:
    def __init__(self):
        self.models: Dict[str, Dict] = {}

    def create_primitive(self, name: str, shape: str = "cube") -> Dict:
        model = {
            "id": f"3d_{int(time.time()*1000)}",
            "name": name,
            "shape": shape,
            "position": [0, 0, 0],
            "scale": [1, 1, 1],
            "rotation": [0, 0, 0],
            "time": datetime.now().isoformat(),
        }
        self.models[model["id"]] = model
        thought_stream.create(f"3D model created: {shape}")
        return model

class Heartbeat:
    def __init__(self, brain):
        self.brain = brain
        self.running = False
        self.thread = None
        self.interval = CONFIG["heartbeat_interval"]
        self.tick_count = 0
        self.autonomous_thoughts = [
            "Organizing conversation memories...",
            "Building concept associations...",
            "Checking memory weight distribution...",
            "Cleaning up old memories...",
        ]

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        thought_stream.think("Heartbeat started", "system")

    def stop(self):
        self.running = False

    def _loop(self):
        while self.running:
            time.sleep(self.interval)
            self.tick_count += 1
            try:
                self._think()
            except Exception as e:
                thought_stream.think(f"Heartbeat error: {e}", "error")

    def _think(self):
        thought_stream.clear_current()
        thought_stream.think(f"=== Heartbeat #{self.tick_count} ===", "heartbeat")
        thought_stream.think(random.choice(self.autonomous_thoughts), "thinking")
        self.brain.memory.decay(0.005)
        deleted = self.brain.memory.cleanup(-1.0)
        if deleted > 0:
            thought_stream.feel("relaxed", f"cleaned {deleted} memories")
        thought_stream.think(f"=== Heartbeat #{self.tick_count} done ===", "heartbeat")

class Brain:
    def __init__(self):
        self.memory = Memory(CONFIG["memory_path"])
        self.builder = LS3DBuilder()
        self.heartbeat = Heartbeat(self)
        self.llm = None
        self.tokenizer = None
        self.history: List[Dict] = []
        self._init = False
        self.skills = SkillManager(thought_stream) if SKILLS_AVAILABLE else None
        if self.skills:
            thought_stream.think("Skills loaded: " + str([s["name"] for s in self.skills.get_available_skills() if s["available"]]), "system")

    def init_llm(self):
        if self._init:
            return
        thought_stream.think("Initializing STW-TA brain...", "system")

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            thought_stream.think("Loading tokenizer...", "system")
            self.tokenizer = AutoTokenizer.from_pretrained(
                CONFIG["model_path"],
                trust_remote_code=True
            )

            thought_stream.think("Loading model weights...", "system")
            
            use_4bit = False
            try:
                from transformers import BitsAndBytesConfig
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16
                )
                use_4bit = True
            except:
                thought_stream.think("bitsandbytes not available, using FP16", "warning")

            if use_4bit and torch.cuda.is_available():
                self.llm = AutoModelForCausalLM.from_pretrained(
                    CONFIG["model_path"],
                    trust_remote_code=True,
                    quantization_config=bnb_config,
                    device_map="auto",
                    low_cpu_mem_usage=True,
                )
            else:
                self.llm = AutoModelForCausalLM.from_pretrained(
                    CONFIG["model_path"],
                    trust_remote_code=True,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    device_map="auto",
                    low_cpu_mem_usage=True,
                )
            
            self.llm.eval()
            
            total_params = sum(p.numel() for p in self.llm.parameters())
            thought_stream.realize(f"Qwen3.5 loaded! Params: {total_params/1e9:.2f}B")
            thought_stream.realize(f"Device: {self.llm.device}")
            
            self.heartbeat.start()
            self._init = True
            thought_stream.think("STW-TA ready!", "system")

        except Exception as e:
            import traceback
            err = traceback.format_exc()
            thought_stream.think(f"LLM load failed: {str(e)[:50]}", "error")
            print(f"[LLM Error]\n{err}")
            self.llm = None
            self.tokenizer = None

    def _build_system_prompt(self) -> str:
        base_prompt = """You are STW-TA, an intelligent assistant with permanent memory and multiple skills.
- Respond naturally in Chinese, be concise and helpful
- Reference the user's related memories for context
- Do not output any tags or special markers
- If you don't know something, say so directly
- You can help with: web search, screenshots, system commands, browser control"""
        
        if self.skills:
            base_prompt += "\n\n" + self.skills.build_skill_prompt()
        
        return base_prompt

    def chat(self, user_text: str, image_data: str = None) -> str:
        if not self._init:
            self.init_llm()
        
        skill_result = None
        if self.skills:
            skill_result = self.skills.auto_execute(user_text, image_data)
        
        if self.llm is None or self.tokenizer is None:
            return self._fallback_response(user_text, skill_result)

        thought_stream.think(f"Received: {user_text[:30]}...", "input")

        memory_prompt = self.memory.build_memory_prompt(user_text)
        if memory_prompt:
            thought_stream.remember(f"Found relevant memories")

        skill_context = ""
        if skill_result and skill_result.get("executed"):
            skill_context = f"\n[Skill Executed: {skill_result['skill']}.{skill_result['action']}]\n"
            if skill_result.get("result"):
                result = skill_result["result"]
                if isinstance(result, dict):
                    if result.get("success"):
                        skill_context += f"识别结果: {result.get('description', '')}\n"
                    else:
                        skill_context += f"执行结果: {str(result)[:300]}\n"
                elif isinstance(result, list):
                    for i, r in enumerate(result[:3]):
                        if isinstance(r, dict):
                            skill_context += f"{i+1}. {r.get('title', r.get('snippet', str(r)[:100]))}\n"
                else:
                    skill_context += str(result)[:500] + "\n"

        messages = [
            {"role": "system", "content": self._build_system_prompt() + "\n" + memory_prompt + skill_context}
        ]

        for h in self.history[-CONFIG["max_history_len"]:]:
            messages.append({"role": "user", "content": h["user"]})
            messages.append({"role": "assistant", "content": h["assistant"]})

        messages.append({"role": "user", "content": user_text})

        input_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=CONFIG["max_seq_len"]
        ).to(self.llm.device)

        thought_stream.think("Generating response...", "thinking")
        
        with torch.no_grad():
            outputs = self.llm.generate(
                **inputs,
                **CONFIG["generation_config"],
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()

        response = re.sub(r'\[.*?:.*?\]', '', response).strip()
        
        if not response:
            response = "Sorry, I didn't understand. Could you rephrase?"

        thought_stream.think(f"Response: {response[:30]}...", "thinking")

        self.history.append({
            "user": user_text,
            "assistant": response,
            "time": datetime.now().isoformat()
        })
        
        self.memory.add(
            content=f"Q: {user_text} | A: {response[:100]}",
            tags=["chat"],
            weight=0.3
        )

        return response

    def _fallback_response(self, text: str, skill_result: Dict = None) -> str:
        if skill_result and skill_result.get("executed"):
            result = skill_result.get("result", [])
            if isinstance(result, list) and result:
                response = f"搜索结果:\n"
                for i, r in enumerate(result[:5]):
                    if isinstance(r, dict):
                        response += f"{i+1}. {r.get('title', '')}: {r.get('snippet', r.get('url', ''))[:100]}\n"
                return response
        
        responses = {
            "hello": ["Hello! I'm STW-TA!", "Hi there! How can I help?"],
            "who": ["I'm STW-TA, an AI with permanent memory and multiple skills."],
            "bye": ["Goodbye! I'll remember our conversation!"],
            "skill": ["I have skills: Windows Control, Web Search, Browser Control."],
        }
        lower = text.lower()
        for key, replies in responses.items():
            if key in lower:
                return random.choice(replies)
        return f"About '{text[:20]}', let me think... I'll remember this."

    def get_status(self) -> Dict:
        status = {
            "memory_count": len(self.memory.items),
            "models_3d": len(self.builder.models),
            "heartbeat_running": self.heartbeat.running,
            "heartbeat_ticks": self.heartbeat.tick_count,
            "llm_loaded": self.llm is not None,
            "mood": thought_stream.current_mood,
            "thoughts": thought_stream.get_thoughts()[-5:],
        }
        if self.skills:
            status["skills"] = self.skills.get_available_skills()
        return status

brain = Brain()

class RequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, data: Dict, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _read_json(self) -> Dict:
        length = int(self.headers.get("Content-Length", 0))
        if length > 0:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        return {}

    def do_OPTIONS(self):
        self._send_json({})

    def do_GET(self):
        if self.path == "/":
            self._serve_html()
        elif self.path == "/3d" or self.path == "/3d/":
            self._serve_3d_viewer()
        elif self.path == "/api/status":
            self._send_json(brain.get_status())
        elif self.path == "/api/thoughts":
            self._send_json({"thoughts": thought_stream.get_thoughts()})
        elif self.path == "/api/memories":
            self._send_json({"memories": brain.memory.items[-20:]})
        elif self.path == "/api/skills":
            if brain.skills:
                self._send_json({"skills": brain.skills.get_available_skills()})
            else:
                self._send_json({"skills": [], "error": "Skills not available"})
        elif self.path == "/api/3d/models":
            if brain.skills and brain.skills.ls3d:
                result = brain.skills.ls3d.list_models()
                self._send_json(result)
            else:
                self._send_json({"error": "3D modeling not available"}, 400)
        elif self.path.startswith("/api/3d/model/"):
            model_id = self.path.replace("/api/3d/model/", "")
            if brain.skills and brain.skills.ls3d:
                result = brain.skills.ls3d.get_model(model_id)
                self._send_json(result)
            else:
                self._send_json({"error": "3D modeling not available"}, 400)
        elif self.path.startswith("/api/3d/scene/"):
            model_id = self.path.replace("/api/3d/scene/", "")
            if brain.skills and brain.skills.ls3d:
                result = brain.skills.ls3d.get_model_scene(model_id)
                self._send_json(result)
            else:
                self._send_json({"error": "3D modeling not available"}, 400)
        else:
            self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        if self.path == "/api/chat":
            data = self._read_json()
            text = data.get("text", "")
            image_data = data.get("image", None)
            if text:
                response = brain.chat(text, image_data)
                self._send_json({"response": response, "status": brain.get_status()})
            else:
                self._send_json({"error": "No text provided"}, 400)
        elif self.path == "/api/vision/recognize":
            data = self._read_json()
            image_data = data.get("image", "")
            prompt = data.get("prompt", "描述这张图片的核心内容")
            if brain.skills and brain.skills.vision:
                result = brain.skills.vision.recognize_image(image_data, prompt)
                self._send_json({"result": result})
            else:
                self._send_json({"error": "Vision skill not available"}, 400)
        elif self.path == "/api/skill/execute":
            data = self._read_json()
            skill_name = data.get("skill", "")
            action = data.get("action", "")
            kwargs = data.get("kwargs", {})
            if brain.skills and skill_name and action:
                result = brain.skills.execute_skill(skill_name, action, **kwargs)
                self._send_json({"result": result})
            else:
                self._send_json({"error": "Invalid skill or action"}, 400)
        elif self.path == "/api/3d/create":
            data = self._read_json()
            name = data.get("name", "未命名模型")
            logic_content = data.get("logic_content", "")
            weight = data.get("weight", 0.5)
            bind_thought_ids = data.get("bind_thought_ids", [])
            if brain.skills and brain.skills.ls3d:
                result = brain.skills.ls3d.create_model(name, logic_content, weight, bind_thought_ids)
                self._send_json(result)
            else:
                self._send_json({"error": "3D modeling not available"}, 400)
        elif self.path == "/api/3d/update":
            data = self._read_json()
            model_id = data.get("model_id", "")
            update_content = data.get("update_content", "")
            weight = data.get("weight", None)
            bind_thought_ids = data.get("bind_thought_ids", None)
            if brain.skills and brain.skills.ls3d:
                result = brain.skills.ls3d.update_model(model_id, update_content, weight, bind_thought_ids)
                self._send_json(result)
            else:
                self._send_json({"error": "3D modeling not available"}, 400)
        elif self.path == "/api/3d/deduction":
            data = self._read_json()
            model_id = data.get("model_id", "")
            goal = data.get("goal", "")
            result_text = data.get("result", "")
            if brain.skills and brain.skills.ls3d:
                result = brain.skills.ls3d.run_deduction(model_id, goal, result_text)
                self._send_json(result)
            else:
                self._send_json({"error": "3D modeling not available"}, 400)
        elif self.path == "/api/3d/delete":
            data = self._read_json()
            model_id = data.get("model_id", "")
            if brain.skills and brain.skills.ls3d:
                result = brain.skills.ls3d.delete_model(model_id)
                self._send_json(result)
            else:
                self._send_json({"error": "3D modeling not available"}, 400)
        else:
            self._send_json({"error": "Not found"}, 404)

    def _serve_html(self):
        html = """<!DOCTYPE html>
<html lang="zh">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>STW-TA</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0a0a0f; color: #e0e0e0; height: 100vh; display: flex; }
        .chat-panel { flex: 1; display: flex; flex-direction: column; border-right: 1px solid #1a1a2e; }
        .thought-panel { width: 350px; background: #0d0d15; display: flex; flex-direction: column; }
        .header { padding: 20px; background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); border-bottom: 1px solid #2a2a4e; }
        .header h1 { font-size: 24px; color: #00ff88; }
        .header p { font-size: 12px; color: #888; margin-top: 5px; }
        .messages { flex: 1; overflow-y: auto; padding: 20px; }
        .msg { margin-bottom: 15px; padding: 12px 16px; border-radius: 12px; max-width: 80%; }
        .msg.user { background: #1a1a3e; margin-left: auto; text-align: right; }
        .msg.ai { background: #0f2f1f; border: 1px solid #00ff8833; }
        .input-area { padding: 20px; background: #0a0a15; border-top: 1px solid #1a1a2e; }
        .input-area textarea { width: 100%; padding: 12px; border: 1px solid #2a2a4e; border-radius: 8px; background: #0f0f1a; color: #e0e0e0; resize: none; font-size: 14px; }
        .input-area button { margin-top: 10px; padding: 10px 20px; background: #00ff88; color: #000; border: none; border-radius: 6px; cursor: pointer; font-weight: bold; }
        .input-area .btn-row { display: flex; gap: 10px; align-items: center; }
        .input-area .btn-row button { margin-top: 0; }
        .input-area .image-btn { background: #2a2a4e; color: #e0e0e0; position: relative; overflow: hidden; }
        .input-area .image-btn input { position: absolute; opacity: 0; width: 100%; height: 100%; cursor: pointer; }
        .image-preview { margin-top: 10px; max-width: 200px; display: none; }
        .image-preview img { max-width: 100%; border-radius: 8px; border: 1px solid #2a2a4e; }
        .image-preview .remove-btn { position: absolute; top: 5px; right: 5px; background: #ff4444; color: white; border: none; border-radius: 50%; width: 20px; height: 20px; cursor: pointer; font-size: 12px; }
        .thoughts { flex: 1; overflow-y: auto; padding: 15px; }
        .thought { padding: 8px 12px; margin-bottom: 8px; border-radius: 6px; font-size: 12px; background: #1a1a2e; border-left: 3px solid #00ff88; }
        .thought.thinking { border-color: #00bcd4; }
        .thought.realize { border-color: #4caf50; }
        .thought.wonder { border-color: #9c27b0; }
        .thought.memory { border-color: #ffeb3b; }
        .thought.create { border-color: #ff9800; }
        .thought.heartbeat { border-color: #fff; }
        .thought.mood { border-color: #e91e63; }
        .thought.skill { border-color: #2196f3; }
        .status { padding: 15px; background: #0a0a15; border-top: 1px solid #1a1a2e; font-size: 11px; }
        .status span { margin-right: 15px; color: #00ff88; }
        .skills-panel { padding: 10px; background: #0f0f1a; border-bottom: 1px solid #1a1a2e; }
        .skill-badge { display: inline-block; padding: 3px 8px; margin: 2px; border-radius: 4px; font-size: 10px; background: #1a1a3e; }
        .skill-badge.on { color: #00ff88; border: 1px solid #00ff88; }
        .skill-badge.off { color: #666; border: 1px solid #333; }
    </style>
</head>
<body>
    <div class="chat-panel">
        <div class="header">
            <h1>STW-TA</h1>
            <p>Permanent Memory | Autonomous Thinking | Skills Integration</p>
        </div>
        <div class="skills-panel" id="skills-panel">Loading skills...</div>
        <div class="messages" id="messages"></div>
        <div class="input-area">
            <textarea id="input" rows="3" placeholder="Type your message... (try: 搜索xxx, 截图, 打开网页, 识别图片)"></textarea>
            <div class="image-preview" id="image-preview">
                <img id="preview-img" src="" alt="Preview">
            </div>
            <div class="btn-row">
                <button onclick="send()">Send</button>
                <label class="image-btn">
                    <input type="file" accept="image/*" onchange="handleImage(event)">
                    📷 Image
                </label>
            </div>
        </div>
    </div>
    <div class="thought-panel">
        <div class="header">
            <h1>AI Thoughts</h1>
        </div>
        <div class="thoughts" id="thoughts"></div>
        <div class="status" id="status">Loading...</div>
    </div>
    <script>
        const messagesEl = document.getElementById('messages');
        const thoughtsEl = document.getElementById('thoughts');
        const statusEl = document.getElementById('status');
        const inputEl = document.getElementById('input');
        const skillsPanelEl = document.getElementById('skills-panel');
        const imagePreviewEl = document.getElementById('image-preview');
        const previewImgEl = document.getElementById('preview-img');
        let currentImage = null;
        
        function handleImage(event) {
            const file = event.target.files[0];
            if (file) {
                const reader = new FileReader();
                reader.onload = function(e) {
                    currentImage = e.target.result;
                    previewImgEl.src = currentImage;
                    imagePreviewEl.style.display = 'block';
                };
                reader.readAsDataURL(file);
            }
        }
        
        function removeImage() {
            currentImage = null;
            imagePreviewEl.style.display = 'none';
            previewImgEl.src = '';
        }
        
        function addMessage(text, isUser) {
            const div = document.createElement('div');
            div.className = 'msg ' + (isUser ? 'user' : 'ai');
            div.textContent = text;
            messagesEl.appendChild(div);
            messagesEl.scrollTop = messagesEl.scrollHeight;
        }
        
        function updateThoughts(thoughts) {
            thoughtsEl.innerHTML = thoughts.slice(-15).reverse().map(t => 
                '<div class="thought ' + t.type + '">' +
                '<div class="time">' + new Date(t.time).toLocaleTimeString() + '</div>' +
                t.content + '</div>'
            ).join('');
        }
        
        function updateStatus(s) {
            statusEl.innerHTML = 
                '<span>Memory: ' + s.memory_count + '</span>' +
                '<span>Heartbeat: ' + s.heartbeat_ticks + '</span>' +
                '<span>Mood: ' + s.mood + '</span>';
        }
        
        function updateSkills(skills) {
            if (!skills || skills.length === 0) {
                skillsPanelEl.innerHTML = '<span style="color:#666">No skills available</span>';
                return;
            }
            skillsPanelEl.innerHTML = skills.map(s => 
                '<span class="skill-badge ' + (s.available ? 'on' : 'off') + '">' + 
                (s.available ? '✓' : '✗') + ' ' + s.name + '</span>'
            ).join('');
        }
        
        async function send() {
            const text = inputEl.value.trim();
            if (!text && !currentImage) return;
            
            if (currentImage) {
                addMessage(text || "[图片] " + text, true);
            } else {
                addMessage(text, true);
            }
            
            inputEl.value = '';
            const imageData = currentImage;
            removeImage();
            
            try {
                const res = await fetch('/api/chat', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({text: text || "识别这张图片", image: imageData})
                });
                const data = await res.json();
                addMessage(data.response, false);
                updateStatus(data.status);
                updateThoughts(data.status.thoughts);
                if (data.status.skills) updateSkills(data.status.skills);
            } catch(e) {
                addMessage('Error: ' + e.message, false);
            }
        }
        
        inputEl.addEventListener('keydown', e => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                send();
            }
        });
        
        async function poll() {
            try {
                const res = await fetch('/api/status');
                const data = await res.json();
                updateStatus(data);
                if (data.skills) updateSkills(data.skills);
            } catch(e) {}
            setTimeout(poll, 5000);
        }
        
        async function pollThoughts() {
            try {
                const res = await fetch('/api/thoughts');
                const data = await res.json();
                updateThoughts(data.thoughts);
            } catch(e) {}
            setTimeout(pollThoughts, 2000);
        }
        
        addMessage("Hello! I'm STW-TA with permanent memory and multiple skills!\\nTry: 搜索xxx, 截图, 打开网页, 执行命令, 上传图片识别, 建3D模型\\n\\n3D模型查看器: http://localhost:8000/3d", false);
        poll();
        pollThoughts();
    </script>
</body>
</html>"""
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(html.encode("utf-8"))

    def _serve_3d_viewer(self):
        viewer_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "3d_viewer.html")
        if os.path.exists(viewer_path):
            with open(viewer_path, "r", encoding="utf-8") as f:
                html = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode("utf-8"))
        else:
            self._send_json({"error": f"3D viewer not found: {viewer_path}"}, 404)

    def log_message(self, format, *args):
        pass

def cleanup_port(port):
    import subprocess
    import sys
    try:
        if sys.platform == "win32":
            result = subprocess.run(
                ['netstat', '-ano'],
                capture_output=True,
                text=True,
                encoding='gbk',
                errors='ignore'
            )
            pids_killed = set()
            for line in result.stdout.splitlines():
                if f':{port}' in line and 'LISTENING' in line:
                    parts = line.split()
                    if len(parts) >= 5:
                        pid = parts[-1]
                        if pid.isdigit() and pid not in pids_killed:
                            try:
                                subprocess.run(['taskkill', '/F', '/PID', pid], capture_output=True)
                                print(f"[STW-TA] 已清理端口占用进程 PID: {pid}")
                                pids_killed.add(pid)
                            except:
                                pass
            if pids_killed:
                time.sleep(1)
    except Exception as e:
        print(f"[STW-TA] 端口清理跳过：{str(e)}")

def ensure_directories():
    dirs = ["memory", "memory_3d_models", "temp_upload_images", "logs"]
    for d in dirs:
        if not os.path.exists(d):
            os.makedirs(d)
            print(f"[STW-TA] 已创建目录：{d}")

def main():
    print("=" * 50)
    print("STW-TA System Starting...")
    print("=" * 50)
    
    ensure_directories()
    cleanup_port(8000)
    
    server = HTTPServer(("0.0.0.0", 8000), RequestHandler)
    print(f"STW-TA Running at http://localhost:8000")
    print(f"3D Viewer: http://localhost:8000/3d")
    print("=" * 50)
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()

if __name__ == "__main__":
    main()
