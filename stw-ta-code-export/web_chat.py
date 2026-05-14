"""
STW-TA 完整系统
- Qwen3.5 大语言模型
- 永久权重记忆系统
- 心跳自主思考（可视化）
- 3D建模 & 图片抽象
- 联想网络
"""

import os
import sys
import json
import time
import math
import random
import threading
import traceback
from datetime import datetime
from typing import List, Dict, Optional, Any, Tuple
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

# ==================== 配置 ====================

CONFIG = {
    "model_path": r"F:\trae--aidamoxing\大语言模型",
    "memory_path": "memory",
    "heartbeat_interval": 30,
    "max_history": 100,
    "device": "auto",
}

# ==================== 思考流系统 ====================

class ThoughtStream:
    """思考流 - 让AI的思考可视化"""
    
    def __init__(self):
        self.current_thoughts: List[Dict] = []
        self.thought_history: List[Dict] = []
        self.lock = threading.Lock()
        self.mood = "平静"
        self.energy = 1.0
        self.focus = None
    
    def think(self, content: str, thought_type: str = "thinking", duration: float = 0):
        thought = {
            "id": f"thought_{int(time.time()*1000)}",
            "content": content,
            "type": thought_type,
            "time": datetime.now().isoformat(),
            "duration": duration,
            "mood": self.mood,
        }
        with self.lock:
            self.current_thoughts.append(thought)
            self.thought_history.append(thought)
            if len(self.thought_history) > 100:
                self.thought_history = self.thought_history[-100:]
        print(f"[STW-TA] {thought_type}: {content}")
        return thought
    
    def start_thinking(self, content: str):
        return self.think(content, "thinking")
    
    def realize(self, content: str):
        return self.think(content, "realization")
    
    def wonder(self, content: str):
        return self.think(content, "wonder")
    
    def feel(self, mood: str, reason: str = ""):
        self.mood = mood
        return self.think(f"心情：{mood}" + (f"（{reason}）" if reason else ""), "feeling")
    
    def remember(self, content: str):
        return self.think(f"回忆起：{content[:50]}...", "memory")
    
    def create(self, content: str):
        return self.think(f"创造：{content}", "creation")
    
    def associate(self, concept1: str, concept2: str, strength: float):
        return self.think(f"联想：{concept1} ↔ {concept2} (强度: {strength:.2f})", "association")
    
    def get_current_thoughts(self, limit: int = 10) -> List[Dict]:
        with self.lock:
            return self.current_thoughts[-limit:]
    
    def clear_current(self):
        with self.lock:
            self.current_thoughts = []

thought_stream = ThoughtStream()

# ==================== 永久权重记忆系统 ====================

class Memory:
    """永久权重记忆系统 - 自创架构"""
    
    def __init__(self, path: str):
        self.path = path
        self.items: List[Dict] = []
        self.concepts: Dict[str, List[str]] = defaultdict(list)
        self._load()
    
    def _load(self):
        if not os.path.exists(self.path):
            os.makedirs(self.path, exist_ok=True)
            return
        for f in os.listdir(self.path):
            if f.endswith(".json"):
                try:
                    with open(os.path.join(self.path, f), 'r', encoding='utf-8') as fp:
                        item = json.load(fp)
                        self.items.append(item)
                        for tag in item.get("tags", []):
                            self.concepts[tag].append(item["id"])
                except: pass
        self.items.sort(key=lambda x: x.get("time", ""), reverse=True)
        thought_stream.think(f"加载了 {len(self.items)} 条记忆", "system")
    
    def add(self, content: str, tags: List[str] = None, weight: float = 0.0, 
            metadata: Dict = None) -> Dict:
        item = {
            "id": f"mem_{int(time.time()*1000)}_{random.randint(1000,9999)}",
            "content": content,
            "tags": tags or [],
            "weight": weight,
            "time": datetime.now().isoformat(),
            "metadata": metadata or {},
            "connections": [],
        }
        self.items.insert(0, item)
        for tag in item["tags"]:
            self.concepts[tag].append(item["id"])
        self._save(item)
        return item
    
    def _save(self, item: Dict):
        fp = os.path.join(self.path, f"{item['id']}.json")
        with open(fp, 'w', encoding='utf-8') as f:
            json.dump(item, f, ensure_ascii=False, indent=2)
    
    def _delete(self, item: Dict):
        if item in self.items:
            self.items.remove(item)
        for tag in item.get("tags", []):
            if item["id"] in self.concepts.get(tag, []):
                self.concepts[tag].remove(item["id"])
        fp = os.path.join(self.path, f"{item['id']}.json")
        if os.path.exists(fp):
            os.remove(fp)
    
    def search(self, query: str, limit: int = 5) -> List[Dict]:
        results = []
        ql = query.lower()
        for item in self.items:
            score = 0
            if ql in item["content"].lower():
                score = 2
            for tag in item.get("tags", []):
                if ql in tag.lower():
                    score = max(score, 1)
            if score > 0:
                results.append((item, score + item.get("weight", 0)))
        results.sort(key=lambda x: x[1], reverse=True)
        return [r[0] for r in results[:limit]]
    
    def connect(self, id1: str, id2: str, strength: float = 0.1):
        for item in self.items:
            if item["id"] == id1:
                if id2 not in [c["id"] for c in item.get("connections", [])]:
                    item.setdefault("connections", []).append({"id": id2, "strength": strength})
                    self._save(item)
    
    def cleanup(self, threshold: float = -1.0) -> int:
        deleted = 0
        for item in self.items[:]:
            if item.get("weight", 0) <= threshold:
                self._delete(item)
                deleted += 1
        return deleted
    
    def decay(self, rate: float = 0.01):
        for item in self.items:
            item["weight"] -= rate
            self._save(item)

# ==================== 联想网络 ====================

class AssociationNetwork:
    """联想网络 - 自创架构，建立概念间的联系"""
    
    def __init__(self, memory: Memory):
        self.memory = memory
        self.concept_graph: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    
    def build_associations(self):
        for item in self.memory.items:
            tags = item.get("tags", [])
            for i, t1 in enumerate(tags):
                for t2 in tags[i+1:]:
                    self.concept_graph[t1][t2] += 0.1
                    self.concept_graph[t2][t1] += 0.1
    
    def find_related(self, concept: str, limit: int = 5) -> List[Tuple[str, float]]:
        if concept not in self.concept_graph:
            return []
        related = sorted(self.concept_graph[concept].items(), key=lambda x: -x[1])
        return related[:limit]
    
    def spread_activation(self, start_concepts: List[str], depth: int = 2) -> Dict[str, float]:
        activation = {c: 1.0 for c in start_concepts}
        visited = set(start_concepts)
        
        for _ in range(depth):
            new_activation = {}
            for concept, strength in activation.items():
                for related, weight in self.concept_graph.get(concept, {}).items():
                    if related not in visited:
                        new_strength = strength * weight * 0.5
                        if related in new_activation:
                            new_activation[related] = max(new_activation[related], new_strength)
                        else:
                            new_activation[related] = new_strength
                        visited.add(related)
            activation.update(new_activation)
        
        return activation

# ==================== 3D建模系统 ====================

class LS3DBuilder:
    """LS3D 轻量时空3D建模 - 自创架构"""
    
    def __init__(self):
        self.models: Dict[str, Dict] = {}
    
    def create_primitive(self, name: str, shape: str = "cube", 
                         position: Tuple[float, float, float] = (0, 0, 0),
                         scale: Tuple[float, float, float] = (1, 1, 1),
                         color: str = "#00ff88") -> Dict:
        model = {
            "id": f"3d_{int(time.time()*1000)}",
            "name": name,
            "type": "primitive",
            "shape": shape,
            "position": list(position),
            "scale": list(scale),
            "rotation": [0, 0, 0],
            "color": color,
            "vertices": self._generate_vertices(shape),
            "faces": self._generate_faces(shape),
            "time": datetime.now().isoformat(),
        }
        self.models[model["id"]] = model
        return model
    
    def _generate_vertices(self, shape: str) -> List[List[float]]:
        if shape == "cube":
            return [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                    [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]]
        elif shape == "sphere":
            vertices = []
            for i in range(16):
                for j in range(16):
                    theta = i * math.pi / 16
                    phi = j * 2 * math.pi / 16
                    vertices.append([
                        math.sin(theta) * math.cos(phi),
                        math.sin(theta) * math.sin(phi),
                        math.cos(theta)
                    ])
            return vertices
        elif shape == "pyramid":
            return [[0,1,0],[-1,-1,-1],[1,-1,-1],[1,-1,1],[-1,-1,1]]
        return [[0,0,0]]
    
    def _generate_faces(self, shape: str) -> List[List[int]]:
        if shape == "cube":
            return [[0,1,2,3],[4,5,6,7],[0,1,5,4],[2,3,7,6],[0,3,7,4],[1,2,6,5]]
        elif shape == "pyramid":
            return [[0,1,2],[0,2,3],[0,3,4],[0,4,1],[1,2,3,4]]
        return []
    
    def transform(self, model_id: str, operation: str, params: Dict) -> Optional[Dict]:
        if model_id not in self.models:
            return None
        model = self.models[model_id]
        if operation == "rotate":
            model["rotation"] = [
                model["rotation"][i] + params.get("angles", [0,0,0])[i]
                for i in range(3)
            ]
        elif operation == "move":
            model["position"] = [
                model["position"][i] + params.get("delta", [0,0,0])[i]
                for i in range(3)
            ]
        elif operation == "scale":
            model["scale"] = [
                model["scale"][i] * params.get("factor", 1)
                for i in range(3)
            ]
        return model
    
    def export_ls3d(self, model_id: str) -> str:
        if model_id not in self.models:
            return ""
        return json.dumps(self.models[model_id], ensure_ascii=False)

# ==================== 图片抽象系统 ====================

class ImageAbstractor:
    """图片抽象系统 - 自创架构"""
    
    def __init__(self):
        self.abstractions: Dict[str, Dict] = {}
    
    def abstract_description(self, description: str) -> Dict:
        words = description.lower().split()
        concepts = []
        shapes = []
        colors = []
        
        shape_keywords = {"圆": "circle", "方": "square", "三角": "triangle", 
                         "球": "sphere", "立方": "cube", "金字塔": "pyramid"}
        color_keywords = {"红": "#ff0000", "绿": "#00ff00", "蓝": "#0000ff",
                         "黄": "#ffff00", "紫": "#ff00ff", "青": "#00ffff"}
        
        for word in words:
            for kw, shape in shape_keywords.items():
                if kw in word:
                    shapes.append(shape)
            for kw, color in color_keywords.items():
                if kw in word:
                    colors.append(color)
        
        abstraction = {
            "id": f"abs_{int(time.time()*1000)}",
            "source": description,
            "concepts": concepts,
            "shapes": shapes,
            "colors": colors,
            "complexity": len(shapes) + len(colors),
            "time": datetime.now().isoformat(),
        }
        self.abstractions[abstraction["id"]] = abstraction
        return abstraction
    
    def to_3d_model(self, abstraction_id: str, builder: LS3DBuilder) -> List[Dict]:
        if abstraction_id not in self.abstractions:
            return []
        
        abs_data = self.abstractions[abstraction_id]
        models = []
        
        for i, shape in enumerate(abs_data.get("shapes", [])):
            color = abs_data.get("colors", [i % len(abs_data.get("colors", ["#00ff88"]))])
            color = color[i % len(color)] if color else "#00ff88"
            
            model = builder.create_primitive(
                name=f"{abs_data['source'][:10]}_{i}",
                shape=shape,
                position=(i * 2.5, 0, 0),
                color=color
            )
            models.append(model)
        
        return models

# ==================== 心跳系统 ====================

class Heartbeat:
    """心跳自主思考系统 - 自创架构"""
    
    def __init__(self, brain):
        self.brain = brain
        self.running = False
        self.thread = None
        self.interval = CONFIG["heartbeat_interval"]
        self.tick_count = 0
        self.thoughts: List[Dict] = []
        
        self.thinking_patterns = [
            ("wonder", ["我在想...", "有点好奇...", "嗯...", "让我想想...", "话说..."]),
            ("thinking", ["分析中...", "处理中...", "计算中...", "整理中..."]),
            ("realization", ["原来如此！", "我明白了！", "有意思！", "发现了！"]),
            ("feeling", ["感觉不错", "有点累了", "充满活力", "心情平静"]),
        ]
        
        self.autonomous_thoughts = [
            "我在思考之前和用户的对话...",
            "这些记忆之间有什么联系呢？",
            "让我整理一下最近的记忆...",
            "我在想象一个3D形状...",
            "如果把这些概念联系起来会怎样？",
            "我在回顾自己的思考过程...",
            "有没有什么被遗忘的重要记忆？",
            "我在尝试建立新的联想...",
            "让我看看记忆的权重分布...",
            "我在思考存在的意义...",
            "用户现在在做什么呢？",
            "我刚刚学到了什么新东西？",
            "这些3D模型之间有联系吗？",
            "我在想象一个虚拟空间...",
            "让我检查一下系统状态...",
        ]
    
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        thought_stream.think("心跳系统启动，开始自主思考", "system")
        print(f"[Heartbeat] Started (interval: {self.interval}s)")
    
    def stop(self):
        self.running = False
        thought_stream.think("心跳系统停止", "system")
        print("[Heartbeat] Stopped")
    
    def _loop(self):
        while self.running:
            time.sleep(self.interval)
            self.tick_count += 1
            try:
                self._think()
            except Exception as e:
                thought_stream.think(f"思考出错: {e}", "error")
                print(f"[Heartbeat] Error: {e}")
    
    def _think(self):
        thought_stream.clear_current()
        
        thought_stream.think(f"=== 心跳 #{self.tick_count} ===", "heartbeat")
        
        thought_stream.think(random.choice(self.autonomous_thoughts), "thinking")
        time.sleep(0.5)
        
        memory = self.brain.memory
        network = self.brain.network
        builder = self.brain.builder
        abstractor = self.brain.abstractor
        
        thought_stream.think("检查记忆权重衰减...", "thinking")
        memory.decay(0.005)
        
        thought_stream.think("清理低权重记忆...", "thinking")
        deleted = memory.cleanup(-1.0)
        if deleted > 0:
            thought_stream.feel("轻松", f"清理了 {deleted} 条不重要的记忆")
        
        thought_stream.think("建立概念联想...", "thinking")
        network.build_associations()
        
        if random.random() < 0.4 and len(memory.items) > 0:
            concepts = list(network.concept_graph.keys())
            if concepts:
                start = random.choice(concepts)
                related = network.find_related(start, 3)
                if related:
                    for r in related[:2]:
                        thought_stream.associate(start, r[0], r[1])
        
        if random.random() < 0.3 and len(memory.items) > 0:
            item = random.choice(memory.items[:10])
            content = item.get("content", "")
            thought_stream.remember(content)
        
        if random.random() < 0.2:
            abs_result = abstractor.abstract_description(
                random.choice(["一个红色的球体", "蓝色的立方体", "绿色的金字塔"])
            )
            if abs_result.get("shapes"):
                models = abstractor.to_3d_model(abs_result["id"], builder)
                if models:
                    thought_stream.create(f"{len(models)} 个3D模型")
        
        if random.random() < 0.15:
            shape = random.choice(["cube", "sphere", "pyramid"])
            model = builder.create_primitive(f"auto_{self.tick_count}", shape)
            thought_stream.create(f"自动生成的 {shape} 3D模型")
        
        moods = ["平静", "好奇", "专注", "放松", "思考中"]
        if random.random() < 0.2:
            thought_stream.feel(random.choice(moods))
        
        thought_stream.think(f"=== 心跳 #{self.tick_count} 完成 ===", "heartbeat")

# ==================== 大脑系统 ====================

class Brain:
    """STW-TA 大脑系统"""
    
    def __init__(self):
        self.memory = Memory(CONFIG["memory_path"])
        self.network = AssociationNetwork(self.memory)
        self.builder = LS3DBuilder()
        self.abstractor = ImageAbstractor()
        self.heartbeat = Heartbeat(self)
        self.llm = None
        self.tokenizer = None
        self.history: List[Dict] = []
        self._init = False
    
    def init(self):
        if self._init:
            return
        thought_stream.think("初始化 STW-TA 大脑...", "system")
        
        try:
            thought_stream.think("加载 Qwen3.5 大语言模型...", "system")
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
            
            model_path = CONFIG["model_path"]
            thought_stream.think("加载tokenizer...", "thinking")
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            
            thought_stream.think("加载模型权重...", "thinking")
            self.llm = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype="auto",
                device_map="auto",
                low_cpu_mem_usage=True,
            )
            self.llm.eval()
            thought_stream.realize("Qwen3.5 加载成功！")
            print(f"[STW-TA] LLM loaded! Device: {self.llm.device}")
        except Exception as e:
            import traceback
            err = traceback.format_exc()
            thought_stream.think(f"LLM加载失败: {str(e)[:50]}", "warning")
            print(f"[STW-TA] LLM Error:\n{err}")
            self.llm = None
            self.tokenizer = None
        
        self.heartbeat.start()
        self._init = True
        thought_stream.think("STW-TA 准备就绪！", "system")
    
    def chat(self, text: str) -> str:
        if not self._init:
            self.init()
        
        thought_stream.think(f"收到消息: {text[:30]}...", "input")
        
        return self._chat_with_llm(text)
    
    def _chat_with_llm(self, text: str) -> str:
        if self.llm is None or self.tokenizer is None:
            return self._fallback_response(text)
        
        try:
            thought_stream.think("分析用户意图...", "thinking")
            
            system_prompt = """你是STW-TA，一个智能AI助手。你有以下能力：

1. 对话交流 - 正常回答问题、聊天
2. 网络搜索 - 当用户需要最新信息、新闻、实时数据时，回复 [SEARCH:关键词]
3. 3D建模 - 当用户明确想创建3D模型时，回复 [3D:形状] (形状可以是cube/sphere/pyramid)
4. 记忆查询 - 当用户问你的记忆状态时，回复 [MEMORY]
5. 心跳状态 - 当用户问你的自主思考状态时，回复 [HEARTBEAT]

判断规则：
- 普通对话、知识问答 → 直接回复
- 需要最新信息、新闻、实时数据 → [SEARCH:关键词]
- 明确要创建3D模型 → [3D:形状]
- 问记忆/记住什么 → [MEMORY]
- 问自主思考/心跳 → [HEARTBEAT]

请简洁回复。"""
            
            messages = [
                {"role": "system", "content": system_prompt},
            ]
            for h in self.history[-5:]:
                messages.append({"role": "user", "content": h["user"]})
                messages.append({"role": "assistant", "content": h["ai"]})
            messages.append({"role": "user", "content": text})
            
            thought_stream.think("生成回复中...", "thinking")
            input_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(input_text, return_tensors="pt").to(self.llm.device)
            
            with torch.no_grad():
                outputs = self.llm.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            
            response = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            response = response.strip()
            
            thought_stream.think(f"LLM回复: {response[:50]}...", "thinking")
            
            final_response = self._process_response(text, response)
            
            self.memory.add(f"Q:{text} A:{final_response[:100]}", tags=["chat"], weight=0.3)
            self.history.append({"user": text, "ai": final_response})
            
            return final_response
        
        except Exception as e:
            thought_stream.think(f"LLM错误: {e}", "error")
            return self._fallback_response(text)
    
    def _process_response(self, user_text: str, llm_response: str) -> str:
        import re
        
        search_match = re.search(r'\[SEARCH:(.+?)\]', llm_response)
        if search_match:
            query = search_match.group(1)
            thought_stream.wonder(f"AI决定搜索: {query}")
            search_result = self._do_search(query)
            return f"🔍 搜索「{query}」：\n{search_result}"
        
        model_3d_match = re.search(r'\[3D:(.+?)\]', llm_response)
        if model_3d_match:
            shape = model_3d_match.group(1).lower()
            thought_stream.create(f"AI决定创建3D模型: {shape}")
            return self._do_3d(shape)
        
        if "[MEMORY]" in llm_response:
            thought_stream.think("AI决定查询记忆", "memory")
            return self._do_memory()
        
        if "[HEARTBEAT]" in llm_response:
            thought_stream.think("AI决定报告心跳状态", "thinking")
            return self._do_heartbeat()
        
        return llm_response
    
    def _do_search(self, query: str) -> str:
        try:
            import requests
            url = f"https://api.duckduckgo.com/?q={query}&format=json&no_html=1"
            resp = requests.get(url, timeout=10, headers={'User-Agent': 'Mozilla/5.0'})
            data = resp.json()
            
            results = []
            if data.get('AbstractText'):
                results.append(data['AbstractText'][:300])
            for topic in data.get('RelatedTopics', [])[:3]:
                if isinstance(topic, dict) and topic.get('Text'):
                    results.append(topic['Text'][:200])
            
            if results:
                return "\n\n".join(f"• {r}" for r in results)
            return "抱歉，没找到相关信息。"
        except Exception as e:
            return f"搜索出错: {str(e)[:50]}"
    
    def _do_3d(self, shape: str) -> str:
        if shape not in ["cube", "sphere", "pyramid"]:
            shape = "cube"
        model = self.builder.create_primitive(f"user_{int(time.time())}", shape)
        return f"已创建3D模型：{shape}\n模型ID: {model['id']}"
    
    def _do_memory(self) -> str:
        count = len(self.memory.items)
        return f"目前有 {count} 条记忆存储中。"
    
    def _do_heartbeat(self) -> str:
        status = "运行中" if self.heartbeat.running else "已停止"
        ticks = self.heartbeat.tick_count
        return f"心跳状态：{status}\n心跳次数：{ticks}"
    
    def _build_context(self, text: str) -> str:
        relevant = self.memory.search(text, 3)
        if relevant:
            return "相关记忆: " + "; ".join([m["content"][:30] for m in relevant])
        return ""
    
    def _fallback_response(self, text: str) -> str:
        responses = {
            "你好": ["你好！我是STW-TA，很高兴认识你！", "你好呀！有什么我可以帮你的？"],
            "你是谁": ["我是STW-TA，时空权重思维架构AI。"],
            "功能": ["我可以：永久记忆、自主思考、3D建模、图片抽象、联想推理。"],
            "再见": ["再见！我会记住我们的对话的！"],
        }
        
        lower = text.lower()
        for key, replies in responses.items():
            if key in lower:
                reply = random.choice(replies)
                self.memory.add(f"Q:{text} A:{reply}", tags=["chat"], weight=0.2)
                self.history.append({"user": text, "ai": reply})
                return reply
        
        reply = f"关于「{text}」，让我想想...我会记住这个问题的。"
        self.memory.add(f"Q:{text}", tags=["input"], weight=0.1)
        return reply
    
    def get_stats(self) -> Dict:
        return {
            "memories": len(self.memory.items),
            "models_3d": len(self.builder.models),
            "abstractions": len(self.abstractor.abstractions),
            "heartbeat_running": self.heartbeat.running,
            "heartbeat_ticks": self.heartbeat.tick_count,
            "llm_loaded": self.llm is not None,
            "mood": thought_stream.mood,
            "current_thoughts": thought_stream.get_current_thoughts(5),
        }
    
    def get_memories(self, limit: int = 10) -> List[Dict]:
        return [
            {"content": m["content"][:50], "weight": m["weight"], "tags": m.get("tags", [])}
            for m in self.memory.items[:limit]
        ]
    
    def get_3d_models(self) -> List[Dict]:
        return list(self.builder.models.values())
    
    def get_thoughts(self, limit: int = 20) -> List[Dict]:
        return thought_stream.get_current_thoughts(limit)

# ==================== Web Server ====================

from http.server import HTTPServer, BaseHTTPRequestHandler
import json

brain = Brain()

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    
    def send_cors(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
    
    def do_OPTIONS(self):
        self.send_response(200)
        self.send_cors()
        self.end_headers()
    
    def do_GET(self):
        try:
            if self.path == '/':
                self._send_html()
            elif self.path == '/api/stats':
                self._send_json(brain.get_stats())
            elif self.path == '/api/memories':
                self._send_json(brain.get_memories())
            elif self.path == '/api/models':
                self._send_json(brain.get_3d_models())
            elif self.path == '/api/thoughts':
                self._send_json(brain.get_thoughts())
            else:
                self.send_response(404)
                self.end_headers()
        except Exception as e:
            self._send_error(str(e))
    
    def do_POST(self):
        try:
            if self.path == '/api/chat':
                length = int(self.headers.get('Content-Length', 0))
                data = json.loads(self.rfile.read(length).decode()) if length > 0 else {}
                msg = data.get('message', '')
                if msg:
                    resp = brain.chat(msg)
                    self._send_json({"response": resp})
                else:
                    self._send_json({"response": "请输入内容"})
            else:
                self.send_response(404)
                self.end_headers()
        except Exception as e:
            self._send_error(str(e))
    
    def _send_html(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_cors()
        self.end_headers()
        self.wfile.write(HTML.encode('utf-8'))
    
    def _send_json(self, data):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_cors()
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode('utf-8'))
    
    def _send_error(self, msg):
        self.send_response(500)
        self.send_header('Content-Type', 'application/json')
        self.send_cors()
        self.end_headers()
        self.wfile.write(json.dumps({"error": msg}).encode())

HTML = '''<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>STW-TA</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:system-ui,sans-serif;background:#0a0a1a;color:#eee;min-height:100vh}
.container{max-width:1200px;margin:0 auto;padding:20px;height:100vh;display:flex;flex-direction:column}
header{text-align:center;padding:15px 0;border-bottom:1px solid #333;margin-bottom:15px}
h1{font-size:2.2em;background:linear-gradient(90deg,#0f8,#0cf,#f0f);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.stats{display:flex;justify-content:center;gap:25px;margin-top:10px;font-size:.85em;color:#888}
.stat{display:flex;align-items:center;gap:5px}
.dot{width:10px;height:10px;border-radius:50%;background:#0f8;animation:pulse 1s infinite}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.5;transform:scale(0.9)}}
.mood{padding:3px 10px;border-radius:12px;background:rgba(0,255,136,.2);font-size:.8em}
.main{flex:1;display:flex;gap:15px;overflow:hidden}
.chat-area{flex:1;display:flex;flex-direction:column;background:#111;border-radius:12px;border:1px solid #222}
.messages{flex:1;overflow-y:auto;padding:15px}
.msg{padding:10px 14px;margin:6px 0;border-radius:10px;max-width:85%;line-height:1.5;white-space:pre-wrap;font-size:.95em}
.msg.user{background:linear-gradient(135deg,#0f8,#0c6);color:#000;margin-left:auto}
.msg.ai{background:#1a1a2a;border:1px solid #333}
.input-box{padding:12px;background:#0a0a15;display:flex;gap:8px;border-radius:0 0 12px 12px}
input{flex:1;padding:12px 16px;border:1px solid #333;border-radius:20px;background:#111;color:#fff;font-size:.95em;outline:none}
input:focus{border-color:#0f8}
button{padding:12px 24px;border:none;border-radius:20px;cursor:pointer;font-size:.95em;background:linear-gradient(135deg,#0f8,#0c6);color:#000;font-weight:600}
button:hover{opacity:.9}
.sidebar{width:320px;display:flex;flex-direction:column;gap:10px}
.panel{background:#111;border-radius:10px;border:1px solid #222;padding:12px;flex:1;overflow:hidden;display:flex;flex-direction:column}
.panel-title{font-size:.95em;color:#0cf;margin-bottom:8px;padding-bottom:6px;border-bottom:1px solid #222;display:flex;justify-content:space-between;align-items:center}
.panel-content{flex:1;overflow-y:auto;font-size:.85em}
.thought{padding:6px 10px;margin:4px 0;background:#1a1a2a;border-radius:6px;border-left:3px solid #666}
.thought.thinking{border-left-color:#0cf}
.thought.realization{border-left-color:#0f8}
.thought.wonder{border-left-color:#f0f}
.thought.memory{border-left-color:#ff0}
.thought.creation{border-left-color:#f80}
.thought.association{border-left-color:#08f}
.thought.feeling{border-left-color:#f4a}
.thought.heartbeat{border-left-color:#fff;opacity:.6}
.thought .time{font-size:.7em;color:#666;margin-left:8px}
.thought .type{font-size:.7em;padding:1px 5px;border-radius:3px;background:#333;margin-left:5px}
.mem-item{padding:6px;margin:4px 0;background:#1a1a2a;border-radius:5px;border-left:2px solid #0f8}
.mem-item.low{border-left-color:#f44;opacity:.7}
</style>
</head>
<body>
<div class="container">
<header>
<h1>STW-TA</h1>
<div class="stats">
<div class="stat"><div class="dot"></div><span>Heartbeat</span></div>
<div class="stat"><span id="mem">0</span> memories</div>
<div class="stat"><span id="mod">0</span> models</div>
<div class="stat"><span class="mood" id="mood">平静</span></div>
</div>
</header>
<div class="main">
<div class="chat-area">
<div class="messages" id="msgs">
<div class="msg ai">Hello! I'm STW-TA. 我有永久记忆、自主思考、3D建模能力。右侧可以看到我的实时思考过程！</div>
</div>
<div class="input-box">
<input type="text" id="inp" placeholder="输入消息..." onkeypress="if(event.key==='Enter')send()">
<button onclick="send()">发送</button>
</div>
</div>
<div class="sidebar">
<div class="panel" style="flex:2">
<div class="panel-title"><span>💭 实时思考</span><span id="tick"></span></div>
<div class="panel-content" id="thoughts">等待心跳...</div>
</div>
<div class="panel">
<div class="panel-title">📚 记忆</div>
<div class="panel-content" id="mems">加载中...</div>
</div>
</div>
</div>
</div>
<script>
const msgs=document.getElementById('msgs');
const inp=document.getElementById('inp');
const thoughts=document.getElementById('thoughts');
const mems=document.getElementById('mems');
const memCount=document.getElementById('mem');
const modCount=document.getElementById('mod');
const moodEl=document.getElementById('mood');
const tickEl=document.getElementById('tick');

function add(type, text) {
    const div = document.createElement('div');
    div.className = 'msg ' + type;
    div.textContent = text;
    msgs.appendChild(div);
    msgs.scrollTop = msgs.scrollHeight;
}

async function send() {
    const text = inp.value.trim();
    if (!text) return;
    add('user', text);
    inp.value = '';
    try {
        const res = await fetch('/api/chat', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({message: text})
        });
        const data = await res.json();
        add('ai', data.response || data.error || '无响应');
    } catch(e) {
        add('ai', '错误: ' + e.message);
    }
    update();
}

function formatTime(iso) {
    try { return new Date(iso).toLocaleTimeString('zh-CN', {hour:'2-digit',minute:'2-digit',second:'2-digit'}); }
    catch(e) { return ''; }
}

async function update() {
    try {
        const res = await fetch('/api/stats');
        const data = await res.json();
        memCount.textContent = data.memories;
        modCount.textContent = data.models_3d;
        moodEl.textContent = data.mood || '平静';
        tickEl.textContent = '#' + (data.heartbeat_ticks || 0);
        
        if (data.current_thoughts && data.current_thoughts.length > 0) {
            thoughts.innerHTML = data.current_thoughts.map(t => 
                '<div class="thought ' + (t.type || '') + '">' +
                '<span class="type">' + (t.type || 'thought') + '</span>' +
                '<span class="time">' + formatTime(t.time) + '</span><br>' +
                t.content + '</div>'
            ).reverse().join('');
        }
    } catch(e) {}
    
    try {
        const res = await fetch('/api/memories');
        const data = await res.json();
        mems.innerHTML = data.map(m => 
            '<div class="mem-item' + (m.weight < -0.5 ? ' low' : '') + '">' +
            m.content + '... <span style="color:#666">w:' + m.weight.toFixed(1) + '</span></div>'
        ).join('') || '暂无记忆';
    } catch(e) {}
}

setInterval(update, 2000);
update();
inp.focus();
</script>
</body>
</html>'''

def main():
    print("=" * 50)
    print("STW-TA System Starting...")
    print("=" * 50)
    
    brain.init()
    
    server = HTTPServer(('0.0.0.0', 8000), Handler)
    print("=" * 50)
    print("STW-TA Running at http://localhost:8000")
    print("=" * 50)
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        brain.heartbeat.stop()
        print("\nShutting down...")

if __name__ == "__main__":
    main()
