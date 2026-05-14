"""
STW-TA 2.0 第五层：主思维全局认知层 + UMSS + 生存进化驱动
语义理解、逻辑推理、语言生成、全局调度、权重校准、生存进化驱动
"""

import time
import json
import uuid
import logging
import threading
import random
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime

logger = logging.getLogger("STW-TA")


class UnifiedSemanticSpace:
    DIMENSION = 1536

    def __init__(self):
        self._vectors: Dict[str, List[float]] = {}
        self._modality_map: Dict[str, str] = {}

    def encode_text(self, text: str, tokenizer=None, model=None) -> List[float]:
        if tokenizer and model:
            try:
                import torch
                inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
                inputs = {k: v.to(model.device) for k, v in inputs.items() if isinstance(v, __import__('torch').Tensor)}
                with torch.no_grad():
                    outputs = model(**inputs, output_hidden_states=True)
                    hidden = outputs.hidden_states[-1]
                    vector = hidden.mean(dim=1).squeeze().tolist()
                    if len(vector) >= self.DIMENSION:
                        return vector[:self.DIMENSION]
                    return vector + [0.0] * (self.DIMENSION - len(vector))
            except Exception as e:
                logger.warning(f"Text encoding failed: {e}")
        return self._simple_hash_vector(text)

    def encode_image(self, image_data: str) -> List[float]:
        return self._simple_hash_vector(f"img_{image_data[:100]}")

    def encode_3d(self, model_data: Dict) -> List[float]:
        content = json.dumps(model_data, sort_keys=True)
        return self._simple_hash_vector(f"3d_{content[:100]}")

    def _simple_hash_vector(self, text: str) -> List[float]:
        import hashlib
        h = hashlib.sha256(text.encode()).hexdigest()
        vector = []
        for i in range(0, min(len(h), self.DIMENSION // 8), 2):
            val = int(h[i:i+2], 16) / 255.0
            vector.extend([val - 0.5] * 8)
        while len(vector) < self.DIMENSION:
            vector.append(0.0)
        return vector[:self.DIMENSION]

    def store(self, item_id: str, vector: List[float], modality: str = "text"):
        self._vectors[item_id] = vector
        self._modality_map[item_id] = modality

    def search(self, query_vector: List[float], limit: int = 5, modality: str = None) -> List[Tuple[str, float]]:
        results = []
        for item_id, vec in self._vectors.items():
            if modality and self._modality_map.get(item_id) != modality:
                continue
            sim = self._cosine_similarity(query_vector, vec)
            if sim > 0.01:
                results.append((item_id, sim))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:limit]

    def cross_modal_search(self, query_vector: List[float], source_modality: str, target_modality: str, limit: int = 5) -> List[Tuple[str, float]]:
        results = []
        for item_id, vec in self._vectors.items():
            if self._modality_map.get(item_id) != target_modality:
                continue
            sim = self._cosine_similarity(query_vector, vec)
            if sim > 0.01:
                results.append((item_id, sim))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:limit]

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)


class MainThought:
    def __init__(
        self,
        mini_thoughts: Dict,
        scheduler,
        memory_store,
        umss: UnifiedSemanticSpace,
        llm=None,
        tokenizer=None,
    ):
        self.mini_thoughts = mini_thoughts
        self.scheduler = scheduler
        self.memory = memory_store
        self.umss = umss
        self.llm = llm
        self.tokenizer = tokenizer
        self.thought_stream: List[Dict] = []
        self.current_mood = "平静"

    def think(self, content: str, thought_type: str = "thinking"):
        entry = {
            "time": datetime.now().isoformat(),
            "content": content,
            "type": thought_type,
        }
        self.thought_stream.append(entry)
        self.thought_stream = self.thought_stream[-50:]
        logger.info(f"[MainThought] {thought_type}: {content}")

    def process_input(self, user_input: str, image_data: str = None) -> Dict:
        self.think(f"Processing input: {user_input[:50]}", "input")

        input_vector = self.umss.encode_text(user_input, self.tokenizer, self.llm)
        self.umss.store(f"input_{int(time.time()*1000)}", input_vector, "text")

        intent_result = self._dispatch_to_thought("language", {
            "action": "intent_recognition",
            "text": user_input,
        })

        intents = []
        if intent_result.get("success") and intent_result.get("data"):
            intents = intent_result["data"].get("intents", ["conversation"])

        memory_results = self.memory.search(user_input, limit=3)
        memory_prompt = ""
        if memory_results:
            memory_prompt = "[Related Memories]\n"
            for i, mem in enumerate(memory_results):
                memory_prompt += f"{i+1}. {mem.content[:100]}\n"
            memory_prompt += "\n"

        sub_tasks = self._plan_subtasks(user_input, intents, image_data)

        if len(sub_tasks) > 1:
            results = self._parallel_execute(sub_tasks)
            fused_result = self._fuse_results(results, user_input)
        else:
            fused_result = self._single_execute(sub_tasks[0] if sub_tasks else {"thought": "language", "task": {"action": "text_generation", "prompt": user_input}})

        self.memory.add(
            content=f"User: {user_input[:200]}",
            modality="text",
            tags=intents,
            weight=0.3,
            semantic_vector=input_vector,
        )

        if fused_result.get("response"):
            self.memory.add(
                content=f"AI: {fused_result['response'][:200]}",
                modality="text",
                tags=intents,
                weight=0.2,
            )

        return fused_result

    def _plan_subtasks(self, user_input: str, intents: List[str], image_data: str = None) -> List[Dict]:
        tasks = []
        has_3d = "3d_modeling" in intents
        has_search = "search" in intents
        has_vision = "vision" in intents or image_data

        if has_3d:
            tasks.append({
                "thought": "ls3d_gaussian",
                "task": {
                    "action": "create_3d_model",
                    "semantic_content": user_input,
                    "precision_level": 0,
                },
                "priority": 8,
            })

        if has_vision and image_data:
            tasks.append({
                "thought": "asvg_visual",
                "task": {
                    "action": "image_recognition",
                    "image_data": image_data,
                },
                "priority": 7,
            })

        if has_search:
            tasks.append({
                "thought": "tool_call",
                "task": {
                    "action": "tool_execute",
                    "tool_name": "web_search",
                    "tool_action": "search",
                    "kwargs": {"query": user_input},
                },
                "priority": 6,
            })

        tasks.append({
            "thought": "language",
            "task": {
                "action": "text_generation",
                "prompt": user_input,
            },
            "priority": 5,
        })

        return tasks

    def _parallel_execute(self, subtasks: List[Dict]) -> List[Dict]:
        from .layer4_scheduler import STWTPMessage
        messages = []
        for subtask in subtasks:
            msg = STWTPMessage(
                sender_id="main_thought",
                receiver_id=subtask["thought"],
                message_type="task_assign",
                content=subtask["task"],
                priority=subtask.get("priority", 5),
            )
            messages.append(msg)
        message_ids = self.scheduler.dispatch_batch(messages)
        return self.scheduler.collect_results(message_ids, timeout=60.0)

    def _single_execute(self, subtask: Dict) -> Dict:
        result = self._dispatch_to_thought(subtask["thought"], subtask["task"])
        return self._format_response(result, "")

    def _dispatch_to_thought(self, thought_type: str, task: Dict) -> Dict:
        from .layer4_scheduler import STWTPMessage
        msg = STWTPMessage(
            sender_id="main_thought",
            receiver_id=thought_type,
            message_type="task_assign",
            content=task,
        )
        msg_id = self.scheduler.dispatch(msg)
        results = self.scheduler.collect_results([msg_id], timeout=30.0)
        if results:
            return results[0]
        return {"success": False, "error": "No result from thought"}

    def _fuse_results(self, results: List[Dict], original_input: str) -> Dict:
        successful = [r for r in results if r.get("success")]
        response_parts = []
        model_data = None

        for result in successful:
            data = result.get("data", {})
            thought_type = result.get("thought_type", "")

            if thought_type == "language" and "text" in data:
                response_parts.append(data["text"])
            elif thought_type == "ls3d_gaussian":
                model_data = data
                if "objects" in data:
                    obj_names = [o.get("name", "?") for o in data["objects"]]
                    response_parts.append(f"已创建3D模型，包含 {len(data['objects'])} 个物体: {', '.join(obj_names)}")
            elif thought_type == "asvg_visual" and "description" in data:
                response_parts.append(f"视觉识别: {data['description']}")
            elif thought_type == "tool_call":
                response_parts.append(f"工具执行完成")

        if not response_parts:
            response_parts.append("我理解了您的输入，正在处理中...")

        response_text = "\n".join(response_parts)

        if len(successful) <= 1:
            try:
                llm_response = self._call_llm_api(original_input)
                if llm_response:
                    response_text = llm_response
            except Exception as e:
                logger.warning(f"LLM API call failed: {e}")

        return {
            "response": response_text,
            "model_data": model_data,
            "num_subtasks": len(results),
            "num_successful": len(successful),
        }

    def _format_response(self, result: Dict, original_input: str) -> Dict:
        if result.get("success") and result.get("data"):
            data = result["data"]
            if "text" in data:
                return {"response": data["text"], "model_data": None, "num_subtasks": 1, "num_successful": 1}
            if "objects" in data:
                return {"response": f"已创建3D模型", "model_data": data, "num_subtasks": 1, "num_successful": 1}
        return {"response": "处理完成", "model_data": None, "num_subtasks": 1, "num_successful": 0}

    def _call_llm_api(self, user_input: str) -> Optional[str]:
        try:
            import urllib.request
            import json as _json

            memory_prompt = ""
            try:
                recent = self.memory.search(user_input, limit=4)
                if recent:
                    memory_prompt = "\n".join(f"- {m.content[:80]}" for m in recent)
            except Exception:
                pass

            system_msg = "你是STW-TA 2.0，一个具有仿生认知架构的智能助手。你可以进行多模态理解、3D建模和深度推理。请简洁回答。"
            if memory_prompt:
                system_msg += f"\n\n[相关记忆]\n{memory_prompt}"

            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_input},
            ]

            payload = _json.dumps({
                "model": "local",
                "messages": messages,
                "max_tokens": 512,
                "temperature": 0.7,
            }).encode("utf-8")

            req = urllib.request.Request(
                "http://localhost:8080/v1/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer sk-local",
                },
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = _json.loads(resp.read().decode("utf-8"))

            content = data["choices"][0]["message"]["content"].strip()
            return content if content else None
        except Exception as e:
            logger.warning(f"LLM API call failed: {e}")
            return None

    def calibrate_weights(self):
        for thought in self.mini_thoughts.values():
            if thought.error_count > 5:
                thought.weight = max(thought.weight - 0.2, -1.0)
            elif thought.execution_count > 10 and thought.error_count == 0:
                thought.weight = min(thought.weight + 0.1, 2.0)
        self.think("Weight calibration completed", "system")


class SurvivalEvolutionDriver:
    def __init__(self, main_thought: MainThought, heartbeat_interval: int = 300):
        self.main_thought = main_thought
        self.heartbeat_interval = heartbeat_interval
        self._running = False
        self._thread = None
        self._tick_count = 0
        self._safety_rules = [
            "Never delete user data without explicit permission",
            "Never expose internal system state to external networks",
            "Always maintain at least one backup of critical memories",
            "Never execute commands that could harm the host system",
            "Always respect user privacy and data sovereignty",
        ]

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info(f"[Evolution] Started with interval {self.heartbeat_interval}s")

    def stop(self):
        self._running = False

    def _loop(self):
        while self._running:
            time.sleep(self.heartbeat_interval)
            self._tick_count += 1
            try:
                self._heartbeat()
            except Exception as e:
                logger.error(f"[Evolution] Heartbeat error: {e}")

    def _heartbeat(self):
        self.main_thought.think(f"=== Heartbeat #{self._tick_count} ===", "heartbeat")

        self.main_thought.memory.decay()
        deleted = self.main_thought.memory.cleanup(-1.0)
        if deleted > 0:
            self.main_thought.think(f"Cleaned {deleted} useless memories", "maintenance")

        self.main_thought.memory.demote()

        if self._tick_count % 5 == 0:
            self.main_thought.calibrate_weights()

        if self._tick_count % 10 == 0:
            self._self_reflect()

        self.main_thought.think(f"=== Heartbeat #{self._tick_count} done ===", "heartbeat")

    def _self_reflect(self):
        reflections = [
            "Reviewing recent interaction patterns for optimization",
            "Checking memory distribution across tiers",
            "Evaluating mini-thought performance metrics",
            "Assessing semantic space coverage",
        ]
        self.main_thought.think(random.choice(reflections), "reflection")

    def get_safety_rules(self) -> List[str]:
        return self._safety_rules

    def get_status(self) -> Dict:
        return {
            "running": self._running,
            "tick_count": self._tick_count,
            "heartbeat_interval": self.heartbeat_interval,
            "safety_rules_count": len(self._safety_rules),
        }
