"""
STW-TA 2.0 第三层：多模态小思维单元层
语言语义、ASVG视觉、LS3D-GS高斯3D、时空记忆、工具调用 5类小思维
"""

import time
import json
import uuid
import logging
import threading
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime

logger = logging.getLogger("STW-TA")


class MiniThought(ABC):
    thought_type: str = "base"
    thought_version: str = "1.0"

    def __init__(self, thought_id: str = None):
        self.id = thought_id or f"{self.thought_type}_{uuid.uuid4().hex[:8]}"
        self.weight: float = 0.5
        self.status: str = "idle"
        self.last_execution_time: float = 0
        self.execution_count: int = 0
        self.error_count: int = 0
        self._lock = threading.Lock()

    @abstractmethod
    def execute(self, task: Dict) -> Dict:
        pass

    @abstractmethod
    def get_capabilities(self) -> List[str]:
        pass

    def get_info(self) -> Dict:
        return {
            "id": self.id,
            "type": self.thought_type,
            "version": self.thought_version,
            "weight": self.weight,
            "status": self.status,
            "execution_count": self.execution_count,
            "error_count": self.error_count,
            "capabilities": self.get_capabilities(),
        }

    def _wrap_result(self, success: bool, data: Any = None, error: str = None) -> Dict:
        self.execution_count += 1
        if success:
            self.weight = min(self.weight + 0.02, 2.0)
        else:
            self.error_count += 1
            self.weight = max(self.weight - 0.1, -1.0)
        self.status = "idle"
        return {
            "success": success,
            "thought_id": self.id,
            "thought_type": self.thought_type,
            "data": data,
            "error": error,
            "execution_time": time.time() - self.last_execution_time,
            "timestamp": datetime.now().isoformat(),
        }


class LanguageSemanticThought(MiniThought):
    thought_type = "language"

    def __init__(self, llm=None, tokenizer=None):
        super().__init__()
        self.llm = llm
        self.tokenizer = tokenizer

    def get_capabilities(self) -> List[str]:
        return ["text_generation", "semantic_parsing", "intent_recognition", "summarization"]

    def execute(self, task: Dict) -> Dict:
        self.status = "executing"
        self.last_execution_time = time.time()
        try:
            action = task.get("action", "text_generation")
            if action == "text_generation":
                return self._generate(task)
            elif action == "semantic_parsing":
                return self._parse_semantic(task)
            elif action == "intent_recognition":
                return self._recognize_intent(task)
            elif action == "summarization":
                return self._summarize(task)
            else:
                return self._wrap_result(False, error=f"Unknown action: {action}")
        except Exception as e:
            return self._wrap_result(False, error=str(e))

    def _generate(self, task: Dict) -> Dict:
        prompt = task.get("prompt", "")
        if not prompt:
            return self._wrap_result(False, error="No prompt provided")
        if self.llm and self.tokenizer:
            try:
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.llm.device)
                outputs = self.llm.generate(**inputs, max_new_tokens=task.get("max_tokens", 256), temperature=0.7)
                text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                return self._wrap_result(True, data={"text": text})
            except Exception as e:
                return self._wrap_result(False, error=str(e))
        return self._wrap_result(True, data={"text": f"[Language] Processed: {prompt[:50]}..."})

    def _parse_semantic(self, task: Dict) -> Dict:
        text = task.get("text", "")
        keywords = [w for w in text.split() if len(w) > 1][:10]
        return self._wrap_result(True, data={"keywords": keywords, "modality": "text"})

    def _recognize_intent(self, task: Dict) -> Dict:
        text = task.get("text", "").lower()
        intents = []
        if any(kw in text for kw in ["搜索", "search", "查"]):
            intents.append("search")
        if any(kw in text for kw in ["建模", "3d", "模型"]):
            intents.append("3d_modeling")
        if any(kw in text for kw in ["截图", "screenshot"]):
            intents.append("screenshot")
        if any(kw in text for kw in ["识别", "recognize", "看"]):
            intents.append("vision")
        if not intents:
            intents.append("conversation")
        return self._wrap_result(True, data={"intents": intents})

    def _summarize(self, task: Dict) -> Dict:
        text = task.get("text", "")
        summary = text[:100] + "..." if len(text) > 100 else text
        return self._wrap_result(True, data={"summary": summary})


class ASVGVisualThought(MiniThought):
    thought_type = "asvg_visual"

    def get_capabilities(self) -> List[str]:
        return ["image_recognition", "visual_feature_extraction", "asvg_generation"]

    def execute(self, task: Dict) -> Dict:
        self.status = "executing"
        self.last_execution_time = time.time()
        try:
            action = task.get("action", "image_recognition")
            if action == "image_recognition":
                return self._recognize(task)
            elif action == "visual_feature_extraction":
                return self._extract_features(task)
            elif action == "asvg_generation":
                return self._generate_asvg(task)
            return self._wrap_result(False, error=f"Unknown action: {action}")
        except Exception as e:
            return self._wrap_result(False, error=str(e))

    def _recognize(self, task: Dict) -> Dict:
        return self._wrap_result(True, data={"description": "Visual recognition processed", "features": []})

    def _extract_features(self, task: Dict) -> Dict:
        return self._wrap_result(True, data={"features": {"colors": [], "shapes": [], "layout": "unknown"}})

    def _generate_asvg(self, task: Dict) -> Dict:
        content = task.get("semantic_content", "")
        svg_elements = self._content_to_svg(content)
        return self._wrap_result(True, data={"svg": svg_elements, "modality": "asvg"})

    def _content_to_svg(self, content: str) -> str:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200"><rect width="200" height="200" fill="#1a1a2e"/><text x="10" y="100" fill="#00ff88" font-size="12">{content[:30]}</text></svg>'


class LS3DGaussianThought(MiniThought):
    thought_type = "ls3d_gaussian"

    OBJECT_TEMPLATES = {
        "桌子": {
            "parts": [
                {"name": "桌面", "type": "box", "position": [0, 0.75, 0], "scale": [1.6, 0.06, 0.9], "color": "#8B5A2B"},
                {"name": "左前腿", "type": "cylinder", "position": [-0.7, 0.375, 0.35], "scale": [0.05, 0.75, 0.05], "color": "#6B3A1B"},
                {"name": "右前腿", "type": "cylinder", "position": [0.7, 0.375, 0.35], "scale": [0.05, 0.75, 0.05], "color": "#6B3A1B"},
                {"name": "左后腿", "type": "cylinder", "position": [-0.7, 0.375, -0.35], "scale": [0.05, 0.75, 0.05], "color": "#6B3A1B"},
                {"name": "右后腿", "type": "cylinder", "position": [0.7, 0.375, -0.35], "scale": [0.05, 0.75, 0.05], "color": "#6B3A1B"},
            ]
        },
        "椅子": {
            "parts": [
                {"name": "座面", "type": "box", "position": [0, 0.45, 0], "scale": [0.5, 0.05, 0.5], "color": "#8B5A2B"},
                {"name": "靠背", "type": "box", "position": [0, 0.8, -0.22], "scale": [0.5, 0.7, 0.04], "color": "#7B4A1B"},
                {"name": "左前腿", "type": "cylinder", "position": [-0.2, 0.225, 0.2], "scale": [0.04, 0.45, 0.04], "color": "#6B3A1B"},
                {"name": "右前腿", "type": "cylinder", "position": [0.2, 0.225, 0.2], "scale": [0.04, 0.45, 0.04], "color": "#6B3A1B"},
                {"name": "左后腿", "type": "cylinder", "position": [-0.2, 0.225, -0.2], "scale": [0.04, 0.45, 0.04], "color": "#6B3A1B"},
                {"name": "右后腿", "type": "cylinder", "position": [0.2, 0.225, -0.2], "scale": [0.04, 0.45, 0.04], "color": "#6B3A1B"},
            ]
        },
        "房子": {
            "parts": [
                {"name": "墙体", "type": "box", "position": [0, 1, 0], "scale": [2, 2, 2], "color": "#E8D5B7"},
                {"name": "屋顶", "type": "cone", "position": [0, 2.6, 0], "scale": [1.6, 1.2, 1.6], "color": "#8B4513"},
                {"name": "门", "type": "box", "position": [0, 0.5, 1.01], "scale": [0.5, 1, 0.02], "color": "#5C3317"},
                {"name": "左窗", "type": "box", "position": [-0.6, 1.2, 1.01], "scale": [0.4, 0.4, 0.02], "color": "#87CEEB"},
                {"name": "右窗", "type": "box", "position": [0.6, 1.2, 1.01], "scale": [0.4, 0.4, 0.02], "color": "#87CEEB"},
            ]
        },
        "树": {
            "parts": [
                {"name": "树干", "type": "cylinder", "position": [0, 0.75, 0], "scale": [0.15, 1.5, 0.15], "color": "#8B4513"},
                {"name": "树冠", "type": "sphere", "position": [0, 2, 0], "scale": [1, 0.8, 1], "color": "#228B22"},
            ]
        },
        "人": {
            "parts": [
                {"name": "头", "type": "sphere", "position": [0, 1.7, 0], "scale": [0.2, 0.25, 0.2], "color": "#FFDAB9"},
                {"name": "身体", "type": "cylinder", "position": [0, 1.1, 0], "scale": [0.3, 0.8, 0.2], "color": "#4169E1"},
                {"name": "左臂", "type": "cylinder", "position": [-0.35, 1.1, 0], "scale": [0.08, 0.7, 0.08], "color": "#4169E1"},
                {"name": "右臂", "type": "cylinder", "position": [0.35, 1.1, 0], "scale": [0.08, 0.7, 0.08], "color": "#4169E1"},
                {"name": "左腿", "type": "cylinder", "position": [-0.12, 0.4, 0], "scale": [0.1, 0.7, 0.1], "color": "#2F4F4F"},
                {"name": "右腿", "type": "cylinder", "position": [0.12, 0.4, 0], "scale": [0.1, 0.7, 0.1], "color": "#2F4F4F"},
            ]
        },
        "电脑": {
            "parts": [
                {"name": "屏幕", "type": "box", "position": [0, 0.9, 0], "scale": [0.8, 0.55, 0.03], "color": "#1a1a2e"},
                {"name": "屏幕边框", "type": "box", "position": [0, 0.9, -0.005], "scale": [0.85, 0.6, 0.02], "color": "#333"},
                {"name": "支架", "type": "cylinder", "position": [0, 0.55, -0.1], "scale": [0.05, 0.3, 0.05], "color": "#555"},
                {"name": "底座", "type": "cylinder", "position": [0, 0.4, -0.1], "scale": [0.3, 0.02, 0.2], "color": "#555"},
                {"name": "键盘", "type": "box", "position": [0, 0.4, 0.3], "scale": [0.6, 0.02, 0.2], "color": "#444"},
            ]
        },
        "车": {
            "parts": [
                {"name": "车身", "type": "box", "position": [0, 0.4, 0], "scale": [1.8, 0.4, 0.9], "color": "#CC0000"},
                {"name": "车顶", "type": "box", "position": [0, 0.75, 0], "scale": [1.2, 0.3, 0.85], "color": "#CC0000"},
                {"name": "左前轮", "type": "cylinder", "position": [-0.55, 0.15, 0.5], "scale": [0.18, 0.3, 0.18], "color": "#222"},
                {"name": "右前轮", "type": "cylinder", "position": [-0.55, 0.15, -0.5], "scale": [0.18, 0.3, 0.18], "color": "#222"},
                {"name": "左后轮", "type": "cylinder", "position": [0.55, 0.15, 0.5], "scale": [0.18, 0.3, 0.18], "color": "#222"},
                {"name": "右后轮", "type": "cylinder", "position": [0.55, 0.15, -0.5], "scale": [0.18, 0.3, 0.18], "color": "#222"},
                {"name": "前挡风", "type": "box", "position": [-0.45, 0.7, 0], "scale": [0.02, 0.28, 0.82], "color": "#87CEEB"},
            ]
        },
        "书架": {
            "parts": [
                {"name": "左侧板", "type": "box", "position": [-0.5, 0.9, 0], "scale": [0.04, 1.8, 0.4], "color": "#8B5A2B"},
                {"name": "右侧板", "type": "box", "position": [0.5, 0.9, 0], "scale": [0.04, 1.8, 0.4], "color": "#8B5A2B"},
                {"name": "背板", "type": "box", "position": [0, 0.9, -0.19], "scale": [1, 1.8, 0.02], "color": "#6B3A1B"},
                {"name": "隔层1", "type": "box", "position": [0, 0.1, 0], "scale": [1, 0.03, 0.4], "color": "#8B5A2B"},
                {"name": "隔层2", "type": "box", "position": [0, 0.55, 0], "scale": [1, 0.03, 0.4], "color": "#8B5A2B"},
                {"name": "隔层3", "type": "box", "position": [0, 1.0, 0], "scale": [1, 0.03, 0.4], "color": "#8B5A2B"},
                {"name": "隔层4", "type": "box", "position": [0, 1.45, 0], "scale": [1, 0.03, 0.4], "color": "#8B5A2B"},
                {"name": "顶板", "type": "box", "position": [0, 1.8, 0], "scale": [1, 0.03, 0.4], "color": "#8B5A2B"},
            ]
        },
        "灯": {
            "parts": [
                {"name": "灯罩", "type": "cone", "position": [0, 1.5, 0], "scale": [0.3, 0.3, 0.3], "color": "#FFFACD"},
                {"name": "灯杆", "type": "cylinder", "position": [0, 0.8, 0], "scale": [0.04, 1.2, 0.04], "color": "#888"},
                {"name": "底座", "type": "cylinder", "position": [0, 0.15, 0], "scale": [0.25, 0.03, 0.25], "color": "#666"},
            ]
        },
        "沙发": {
            "parts": [
                {"name": "坐垫", "type": "box", "position": [0, 0.35, 0], "scale": [1.6, 0.3, 0.7], "color": "#8B0000"},
                {"name": "靠背", "type": "box", "position": [0, 0.7, -0.28], "scale": [1.6, 0.6, 0.12], "color": "#8B0000"},
                {"name": "左扶手", "type": "box", "position": [-0.75, 0.5, 0], "scale": [0.12, 0.4, 0.7], "color": "#6B0000"},
                {"name": "右扶手", "type": "box", "position": [0.75, 0.5, 0], "scale": [0.12, 0.4, 0.7], "color": "#6B0000"},
            ]
        },
        "床": {
            "parts": [
                {"name": "床架", "type": "box", "position": [0, 0.25, 0], "scale": [1.6, 0.3, 2.2], "color": "#8B5A2B"},
                {"name": "床垫", "type": "box", "position": [0, 0.45, 0], "scale": [1.5, 0.1, 2.1], "color": "#FFF8DC"},
                {"name": "枕头", "type": "box", "position": [0, 0.55, -0.8], "scale": [0.5, 0.1, 0.3], "color": "#FFFAF0"},
                {"name": "床头板", "type": "box", "position": [0, 0.7, -1.05], "scale": [1.6, 0.7, 0.06], "color": "#6B3A1B"},
            ]
        },
        "门": {
            "parts": [
                {"name": "门板", "type": "box", "position": [0, 1.05, 0], "scale": [0.9, 2.1, 0.06], "color": "#8B5A2B"},
                {"name": "门把手", "type": "sphere", "position": [0.35, 1.0, 0.04], "scale": [0.04, 0.04, 0.04], "color": "#DAA520"},
                {"name": "门框左", "type": "box", "position": [-0.48, 1.05, 0], "scale": [0.06, 2.1, 0.1], "color": "#6B3A1B"},
                {"name": "门框右", "type": "box", "position": [0.48, 1.05, 0], "scale": [0.06, 2.1, 0.1], "color": "#6B3A1B"},
                {"name": "门框上", "type": "box", "position": [0, 2.12, 0], "scale": [1.02, 0.06, 0.1], "color": "#6B3A1B"},
            ]
        },
        "窗": {
            "parts": [
                {"name": "窗框", "type": "box", "position": [0, 1.3, 0], "scale": [1.0, 1.0, 0.06], "color": "#FFF"},
                {"name": "玻璃", "type": "box", "position": [0, 1.3, 0], "scale": [0.9, 0.9, 0.02], "color": "#87CEEB"},
                {"name": "横框", "type": "box", "position": [0, 1.3, 0.01], "scale": [0.9, 0.04, 0.04], "color": "#DDD"},
                {"name": "竖框", "type": "box", "position": [0, 1.3, 0.01], "scale": [0.04, 0.9, 0.04], "color": "#DDD"},
            ]
        },
        "杯子": {
            "parts": [
                {"name": "杯身", "type": "cylinder", "position": [0, 0.5, 0], "scale": [0.12, 0.5, 0.12], "color": "#FFFAF0"},
                {"name": "把手", "type": "torus", "position": [0.15, 0.5, 0], "scale": [0.06, 0.06, 0.06], "color": "#FFFAF0"},
            ]
        },
        "花瓶": {
            "parts": [
                {"name": "瓶身", "type": "cylinder", "position": [0, 0.4, 0], "scale": [0.12, 0.6, 0.12], "color": "#4169E1"},
                {"name": "瓶口", "type": "cylinder", "position": [0, 0.75, 0], "scale": [0.08, 0.1, 0.08], "color": "#4169E1"},
                {"name": "花朵", "type": "sphere", "position": [0, 0.9, 0], "scale": [0.1, 0.1, 0.1], "color": "#FF69B4"},
            ]
        },
        "电视": {
            "parts": [
                {"name": "屏幕", "type": "box", "position": [0, 0.7, 0], "scale": [1.2, 0.7, 0.04], "color": "#111"},
                {"name": "边框", "type": "box", "position": [0, 0.7, -0.005], "scale": [1.25, 0.75, 0.02], "color": "#333"},
                {"name": "支架", "type": "box", "position": [0, 0.28, -0.05], "scale": [0.3, 0.05, 0.15], "color": "#555"},
                {"name": "底座", "type": "box", "position": [0, 0.25, -0.05], "scale": [0.5, 0.02, 0.2], "color": "#555"},
            ]
        },
        "猫": {
            "parts": [
                {"name": "身体", "type": "cylinder", "position": [0, 0.2, 0], "scale": [0.15, 0.2, 0.1], "color": "#FF8C00"},
                {"name": "头", "type": "sphere", "position": [0, 0.35, 0.12], "scale": [0.1, 0.08, 0.1], "color": "#FF8C00"},
                {"name": "左耳", "type": "cone", "position": [-0.05, 0.43, 0.12], "scale": [0.03, 0.06, 0.03], "color": "#FF8C00"},
                {"name": "右耳", "type": "cone", "position": [0.05, 0.43, 0.12], "scale": [0.03, 0.06, 0.03], "color": "#FF8C00"},
                {"name": "尾巴", "type": "cylinder", "position": [0, 0.25, -0.18], "scale": [0.02, 0.15, 0.02], "color": "#FF8C00"},
            ]
        },
    }

    GROUND_OBJECTS = {
        "草地": {"type": "plane", "color": "#2d5a1e", "scale": [20, 1, 20], "position": [0, -0.01, 0]},
        "地板": {"type": "plane", "color": "#8B7355", "scale": [10, 1, 10], "position": [0, -0.01, 0]},
        "天空": {"type": "sky", "color": "#1a1a3e"},
    }

    def get_capabilities(self) -> List[str]:
        return ["create_3d_model", "update_3d_model", "gaussian_splat_generation", "3d_deduction", "generate_lod_gaussians"]

    def execute(self, task: Dict) -> Dict:
        self.status = "executing"
        self.last_execution_time = time.time()
        try:
            action = task.get("action", "create_3d_model")
            if action == "create_3d_model":
                return self._create_model(task)
            elif action == "update_3d_model":
                return self._update_model(task)
            elif action == "gaussian_splat_generation":
                return self._generate_gaussian(task)
            elif action == "3d_deduction":
                return self._deduction(task)
            elif action == "generate_lod_gaussians":
                return self._generate_lod_gaussians(task)
            return self._wrap_result(False, error=f"Unknown action: {action}")
        except Exception as e:
            return self._wrap_result(False, error=str(e))

    def _create_model(self, task: Dict) -> Dict:
        semantic_content = task.get("semantic_content", "")
        precision = task.get("precision_level", 0)
        objects = self._semantic_to_3d_objects(semantic_content, precision)
        return self._wrap_result(True, data={
            "objects": objects,
            "model_type": "gaussian_splat" if precision >= 1 else "composite",
            "precision_level": precision,
        })

    def _match_template(self, content: str) -> Optional[str]:
        content_lower = content.lower()
        for key in self.OBJECT_TEMPLATES:
            if key in content_lower:
                return key
        aliases = {
            "desk": "桌子", "table": "桌子", "桌": "桌子",
            "chair": "椅子", "椅": "椅子",
            "house": "房子", "building": "房子", "房": "房子", "楼": "房子",
            "tree": "树", "树木": "树",
            "person": "人", "human": "人", "人": "人",
            "computer": "电脑", "pc": "电脑", "电脑": "电脑",
            "car": "车", "vehicle": "车", "汽车": "车", "车": "车",
            "bookshelf": "书架", "书架": "书架", "书柜": "书架",
            "lamp": "灯", "light": "灯", "灯": "灯",
            "sofa": "沙发", "couch": "沙发", "沙发": "沙发",
            "bed": "床", "床": "床",
            "door": "门", "门": "门",
            "window": "窗", "窗户": "窗", "窗": "窗",
            "cup": "杯子", "mug": "杯子", "杯": "杯子",
            "vase": "花瓶", "花瓶": "花瓶",
            "tv": "电视", "television": "电视", "电视": "电视",
            "cat": "猫", "猫": "猫",
        }
        for alias, target in aliases.items():
            if alias in content_lower:
                return target
        return None

    def _semantic_to_3d_objects(self, content: str, precision: int = 0) -> List[Dict]:
        objects = []
        matched_keys = []
        remaining = content

        for key in self.OBJECT_TEMPLATES:
            if key in content:
                matched_keys.append(key)
                remaining = remaining.replace(key, "").strip()

        if not matched_keys:
            matched_key = self._match_template(content)
            if matched_key:
                matched_keys = [matched_key]

        if matched_keys:
            offset_x = 0
            for i, key in enumerate(matched_keys):
                template = self.OBJECT_TEMPLATES[key]
                for part in template["parts"]:
                    obj = dict(part)
                    obj["position"] = [
                        part["position"][0] + offset_x,
                        part["position"][1],
                        part["position"][2],
                    ]
                    if precision >= 1:
                        obj["gaussian_params"] = {
                            "num_points": 100 * (precision + 1),
                            "opacity": 0.9,
                            "sh_degree": precision,
                        }
                    objects.append(obj)
                offset_x += 3
        else:
            objects = self._generate_abstract_scene(content, precision)

        return objects

    def _generate_abstract_scene(self, content: str, precision: int = 0) -> List[Dict]:
        import random
        import math
        keywords = [w for w in content.replace("建3D模型", "").replace("建模", "").replace("：", " ").replace(":", " ").split() if len(w) > 1]
        objects = []
        num_nodes = max(len(keywords), 3)
        for i in range(num_nodes):
            angle = (2 * math.pi * i) / num_nodes
            radius = 2.5
            x = radius * math.cos(angle)
            z = radius * math.sin(angle)
            shape_types = ["box", "sphere", "cylinder", "cone", "torus"]
            obj = {
                "name": keywords[i] if i < len(keywords) else f"概念{i+1}",
                "type": shape_types[i % len(shape_types)],
                "position": [x, 0.5, z],
                "scale": [0.6, 0.6, 0.6],
                "color": f"#{random.randint(50,200):02x}{random.randint(100,255):02x}{random.randint(50,200):02x}",
                "logic": keywords[i] if i < len(keywords) else f"概念节点{i+1}",
            }
            if i == 0:
                obj["position"] = [0, 0.8, 0]
                obj["scale"] = [1.0, 1.0, 1.0]
                obj["color"] = "#00ff88"
                obj["name"] = "核心概念"
            objects.append(obj)

        for i in range(num_nodes):
            for j in range(i + 1, min(i + 2, num_nodes)):
                mid_x = (objects[i]["position"][0] + objects[j]["position"][0]) / 2
                mid_z = (objects[i]["position"][2] + objects[j]["position"][2]) / 2
                dx = objects[j]["position"][0] - objects[i]["position"][0]
                dz = objects[j]["position"][2] - objects[i]["position"][2]
                length = math.sqrt(dx * dx + dz * dz)
                angle_rad = math.atan2(dz, dx)
                objects.append({
                    "name": f"关联_{i}_{j}",
                    "type": "link",
                    "position": [mid_x, 0.3, mid_z],
                    "scale": [length, 0.02, 0.02],
                    "rotation": [0, -angle_rad, 0],
                    "color": "#00ff8844",
                    "logic": f"{objects[i]['name']} -> {objects[j]['name']}",
                })
        return objects

    def _update_model(self, task: Dict) -> Dict:
        return self._wrap_result(True, data={"updated": True})

    def _generate_gaussian(self, task: Dict) -> Dict:
        content = task.get("semantic_content", "")
        precision = task.get("precision_level", 0)
        objects = self._semantic_to_3d_objects(content, precision)
        gaussians = self._objects_to_gaussians(objects, precision)
        return self._wrap_result(True, data={
            "gaussian_points": gaussians,
            "num_points": len(gaussians),
            "objects": objects,
            "model_type": "gaussian_splat",
            "precision_level": precision,
        })

    def _generate_lod_gaussians(self, task: Dict) -> Dict:
        content = task.get("semantic_content", "")
        objects = task.get("objects", None)
        if not objects:
            objects = self._semantic_to_3d_objects(content, 0)

        lod_levels = {}
        for lod in range(4):
            density_map = {0: 15, 1: 40, 2: 80, 3: 160}
            density = density_map.get(lod, 40)
            gaussians = self._objects_to_gaussians(objects, lod, density)
            lod_levels[f"lod{lod}"] = {
                "gaussians": gaussians,
                "count": len(gaussians),
                "density": density,
            }

        return self._wrap_result(True, data={
            "lod_levels": lod_levels,
            "total_gaussians": sum(l["count"] for l in lod_levels.values()),
            "objects": objects,
        })

    def _objects_to_gaussians(self, objects: List[Dict], precision: int = 0, density: int = 80) -> List[Dict]:
        import random
        import math
        gaussians = []

        for obj in objects:
            pos = obj.get("position", [0, 0, 0])
            scale = obj.get("scale", [1, 1, 1])
            color = obj.get("color", "#ffffff")
            obj_type = (obj.get("type", "box")).lower()

            rgb = self._hex_to_rgb(color)
            volume = abs(scale[0]) * abs(scale[1]) * abs(scale[2])
            num_points = max(int(density * math.sqrt(max(volume, 0.01))), 6)

            for _ in range(num_points):
                lx, ly, lz = 0, 0, 0
                sx, sy, sz = 0.06, 0.06, 0.06

                if obj_type == "sphere":
                    r = math.cbrt(random.random())
                    theta = random.random() * 2 * math.pi
                    phi = math.acos(2 * random.random() - 1)
                    lx = r * math.sin(phi) * math.cos(theta) * scale[0] * 0.5
                    ly = r * math.sin(phi) * math.sin(theta) * scale[1] * 0.5
                    lz = r * math.cos(phi) * scale[2] * 0.5
                    gs = 0.08 + random.random() * 0.06
                    sx, sy, sz = gs, gs, gs
                elif obj_type == "cylinder":
                    angle = random.random() * 2 * math.pi
                    r = math.sqrt(random.random()) * 0.5
                    lx = r * math.cos(angle) * scale[0]
                    ly = (random.random() - 0.5) * scale[1]
                    lz = r * math.sin(angle) * scale[2]
                    gs = 0.06 + random.random() * 0.04
                    sx, sy, sz = gs, gs * 1.5, gs
                elif obj_type == "cone":
                    t = random.random()
                    angle = random.random() * 2 * math.pi
                    r = (1 - t) * 0.5 * math.sqrt(random.random())
                    lx = r * math.cos(angle) * scale[0]
                    ly = (t - 0.5) * scale[1]
                    lz = r * math.sin(angle) * scale[2]
                    gs = 0.06 + random.random() * 0.04
                    sx, sy, sz = gs, gs, gs
                elif obj_type == "torus":
                    R, rr = 0.5, 0.15
                    a1 = random.random() * 2 * math.pi
                    a2 = random.random() * 2 * math.pi
                    lx = (R + rr * math.cos(a2)) * math.cos(a1) * scale[0]
                    ly = rr * math.sin(a2) * scale[1]
                    lz = (R + rr * math.cos(a2)) * math.sin(a1) * scale[2]
                    gs = 0.04 + random.random() * 0.03
                    sx, sy, sz = gs, gs, gs
                elif obj_type == "plane":
                    lx = (random.random() - 0.5) * scale[0]
                    ly = (random.random() - 0.5) * 0.02
                    lz = (random.random() - 0.5) * scale[2]
                    gs = 0.1 + random.random() * 0.08
                    sx, sy, sz = gs * 2, gs * 0.3, gs * 2
                elif obj_type == "link":
                    lx = (random.random() - 0.5) * scale[0]
                    gs = 0.03
                    sx, sy, sz = gs, gs, gs
                else:
                    lx = (random.random() - 0.5) * scale[0]
                    ly = (random.random() - 0.5) * scale[1]
                    lz = (random.random() - 0.5) * scale[2]
                    if random.random() < 0.7:
                        face = random.randint(0, 5)
                        if face == 0: lx = scale[0] * 0.5
                        elif face == 1: lx = -scale[0] * 0.5
                        elif face == 2: ly = scale[1] * 0.5
                        elif face == 3: ly = -scale[1] * 0.5
                        elif face == 4: lz = scale[2] * 0.5
                        elif face == 5: lz = -scale[2] * 0.5
                    gs = 0.06 + random.random() * 0.05
                    sx, sy, sz = gs, gs, gs

                color_var = 0.08
                cr = max(0, min(1, rgb[0] + (random.random() - 0.5) * color_var))
                cg = max(0, min(1, rgb[1] + (random.random() - 0.5) * color_var))
                cb = max(0, min(1, rgb[2] + (random.random() - 0.5) * color_var))

                opacity = 0.6 + random.random() * 0.35

                rx = (random.random() - 0.5) * 0.3
                ry = (random.random() - 0.5) * 0.3
                rz = (random.random() - 0.5) * 0.3
                rw = 1.0
                rl = math.sqrt(rx*rx + ry*ry + rz*rz + rw*rw)

                gaussians.append({
                    "position": [pos[0] + lx, pos[1] + ly, pos[2] + lz],
                    "color": [cr, cg, cb],
                    "opacity": opacity,
                    "scale": [sx, sy, sz],
                    "rotation": [rx/rl, ry/rl, rz/rl, rw/rl],
                    "sh_coefficients": [cr, cg, cb] + [0.0] * 45,
                    "lod": precision,
                })

        return gaussians

    @staticmethod
    def _hex_to_rgb(hex_color: str) -> List[float]:
        if not hex_color or hex_color[0] != '#':
            return [0.8, 0.8, 0.8]
        try:
            r = int(hex_color[1:3], 16) / 255.0
            g = int(hex_color[3:5], 16) / 255.0
            b = int(hex_color[5:7], 16) / 255.0
            return [r, g, b]
        except (ValueError, IndexError):
            return [0.8, 0.8, 0.8]

    def _deduction(self, task: Dict) -> Dict:
        goal = task.get("goal", "")
        return self._wrap_result(True, data={"deduction_result": f"推演完成: {goal}", "confidence": 0.7})


class SpatiotemporalMemoryThought(MiniThought):
    thought_type = "spatiotemporal_memory"

    def __init__(self, memory_store=None):
        super().__init__()
        self.memory_store = memory_store

    def get_capabilities(self) -> List[str]:
        return ["memory_store", "memory_search", "memory_consolidate", "memory_cleanup"]

    def execute(self, task: Dict) -> Dict:
        self.status = "executing"
        self.last_execution_time = time.time()
        try:
            action = task.get("action", "memory_search")
            if action == "memory_store":
                return self._store(task)
            elif action == "memory_search":
                return self._search(task)
            elif action == "memory_consolidate":
                return self._consolidate(task)
            elif action == "memory_cleanup":
                return self._cleanup(task)
            return self._wrap_result(False, error=f"Unknown action: {action}")
        except Exception as e:
            return self._wrap_result(False, error=str(e))

    def _store(self, task: Dict) -> Dict:
        if self.memory_store:
            item = self.memory_store.add(
                content=task.get("content", ""),
                modality=task.get("modality", "text"),
                tags=task.get("tags", []),
                weight=task.get("weight", 0.2),
                semantic_vector=task.get("semantic_vector"),
                metadata=task.get("metadata", {}),
            )
            return self._wrap_result(True, data={"memory_id": item.id})
        return self._wrap_result(False, error="Memory store not available")

    def _search(self, task: Dict) -> Dict:
        if self.memory_store:
            results = self.memory_store.search(task.get("query", ""), limit=task.get("limit", 5))
            return self._wrap_result(True, data={"results": [r.to_dict() for r in results]})
        return self._wrap_result(False, error="Memory store not available")

    def _consolidate(self, task: Dict) -> Dict:
        if self.memory_store:
            self.memory_store.demote()
            return self._wrap_result(True, data={"consolidated": True})
        return self._wrap_result(False, error="Memory store not available")

    def _cleanup(self, task: Dict) -> Dict:
        if self.memory_store:
            deleted = self.memory_store.cleanup(task.get("threshold", -1.0))
            return self._wrap_result(True, data={"deleted": deleted})
        return self._wrap_result(False, error="Memory store not available")


class ToolCallThought(MiniThought):
    thought_type = "tool_call"

    def __init__(self, mcp_registry=None):
        super().__init__()
        self.mcp_registry = mcp_registry

    def get_capabilities(self) -> List[str]:
        caps = ["tool_execute", "tool_list"]
        if self.mcp_registry:
            for tool in self.mcp_registry.list_tools():
                for cap in tool.get("capabilities", []):
                    caps.append(f"tool_{tool['name']}_{cap}")
        return caps

    def execute(self, task: Dict) -> Dict:
        self.status = "executing"
        self.last_execution_time = time.time()
        try:
            action = task.get("action", "tool_list")
            if action == "tool_list":
                if self.mcp_registry:
                    return self._wrap_result(True, data={"tools": self.mcp_registry.list_tools()})
                return self._wrap_result(False, error="MCP registry not available")
            elif action == "tool_execute":
                tool_name = task.get("tool_name", "")
                tool_action = task.get("tool_action", "")
                kwargs = task.get("kwargs", {})
                if self.mcp_registry:
                    result = self.mcp_registry.execute(tool_name, tool_action, **kwargs)
                    return self._wrap_result(True, data=result)
                return self._wrap_result(False, error="MCP registry not available")
            return self._wrap_result(False, error=f"Unknown action: {action}")
        except Exception as e:
            return self._wrap_result(False, error=str(e))


class MiniThoughtFactory:
    @staticmethod
    def create_all(
        llm=None,
        tokenizer=None,
        memory_store=None,
        mcp_registry=None,
    ) -> Dict[str, MiniThought]:
        thoughts = {
            "language": LanguageSemanticThought(llm, tokenizer),
            "asvg_visual": ASVGVisualThought(),
            "ls3d_gaussian": LS3DGaussianThought(),
            "spatiotemporal_memory": SpatiotemporalMemoryThought(memory_store),
            "tool_call": ToolCallThought(mcp_registry),
        }
        return thoughts
