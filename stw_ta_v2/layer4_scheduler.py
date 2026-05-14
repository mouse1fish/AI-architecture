"""
STW-TA 2.0 第四层：并行调度与协同层
仿生任务调度、主-小思维通信(STW-TP 1.0)、资源隔离、冲突解决、异步结果推送
"""

import time
import json
import uuid
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime
from collections import deque
from concurrent.futures import ThreadPoolExecutor, Future

logger = logging.getLogger("STW-TA")


class STWTPMessage:
    PROTOCOL_VERSION = "1.0"

    def __init__(
        self,
        sender_id: str,
        receiver_id: str,
        message_type: str,
        content: Dict,
        semantic_vector: List[float] = None,
        priority: int = 5,
        timeout: int = 300,
    ):
        self.protocol_version = self.PROTOCOL_VERSION
        self.message_id = f"msg_{uuid.uuid4().hex[:12]}"
        self.sender_id = sender_id
        self.receiver_id = receiver_id
        self.message_type = message_type
        self.priority = max(1, min(10, priority))
        self.timeout = timeout
        self.semantic_vector = semantic_vector or []
        self.content = content
        self.timestamp = time.time()

    def to_dict(self) -> Dict:
        return {
            "protocol_version": self.protocol_version,
            "message_id": self.message_id,
            "sender_id": self.sender_id,
            "receiver_id": self.receiver_id,
            "message_type": self.message_type,
            "priority": self.priority,
            "timeout": self.timeout,
            "semantic_vector": self.semantic_vector[:10] if self.semantic_vector else [],
            "content": self.content,
            "timestamp": self.timestamp,
        }


class TaskQueue:
    def __init__(self):
        self._queue: List[STWTPMessage] = []
        self._lock = threading.Lock()

    def push(self, message: STWTPMessage):
        with self._lock:
            self._queue.append(message)
            self._queue.sort(key=lambda m: m.priority, reverse=True)

    def pop(self) -> Optional[STWTPMessage]:
        with self._lock:
            if self._queue:
                return self._queue.pop(0)
        return None

    def peek(self) -> Optional[STWTPMessage]:
        with self._lock:
            if self._queue:
                return self._queue[0]
        return None

    def size(self) -> int:
        with self._lock:
            return len(self._queue)

    def is_empty(self) -> bool:
        with self._lock:
            return len(self._queue) == 0


class ResultQueue:
    def __init__(self):
        self._results: Dict[str, Dict] = {}
        self._lock = threading.Lock()
        self._events: Dict[str, threading.Event] = {}

    def put(self, message_id: str, result: Dict):
        with self._lock:
            self._results[message_id] = result
            if message_id in self._events:
                self._events[message_id].set()

    def get(self, message_id: str, timeout: float = 30.0) -> Optional[Dict]:
        event = threading.Event()
        with self._lock:
            if message_id in self._results:
                return self._results.pop(message_id)
            self._events[message_id] = event
        event.wait(timeout=timeout)
        with self._lock:
            self._events.pop(message_id, None)
            return self._results.pop(message_id, None)

    def get_all(self) -> Dict[str, Dict]:
        with self._lock:
            results = dict(self._results)
            self._results.clear()
            return results


class BionicScheduler:
    def __init__(self, mini_thoughts: Dict, max_workers: int = 4):
        self.mini_thoughts = mini_thoughts
        self.max_workers = max_workers
        self.task_queue = TaskQueue()
        self.result_queue = ResultQueue()
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._running = False
        self._active_tasks: Dict[str, Future] = {}
        self._lock = threading.Lock()
        self._stats = {
            "total_dispatched": 0,
            "total_completed": 0,
            "total_failed": 0,
            "total_timeout": 0,
        }

    def start(self):
        self._running = True
        logger.info(f"[Scheduler] Started with {self.max_workers} workers")

    def stop(self):
        self._running = False
        self._executor.shutdown(wait=False)
        logger.info("[Scheduler] Stopped")

    def dispatch(self, message: STWTPMessage) -> str:
        self.task_queue.push(message)
        self._stats["total_dispatched"] += 1
        self._try_execute_next()
        return message.message_id

    def dispatch_batch(self, messages: List[STWTPMessage]) -> List[str]:
        message_ids = []
        for msg in messages:
            self.task_queue.push(msg)
            self._stats["total_dispatched"] += 1
            message_ids.append(msg.message_id)
        for _ in range(min(len(messages), self.max_workers)):
            self._try_execute_next()
        return message_ids

    def _try_execute_next(self):
        with self._lock:
            active_count = len(self._active_tasks)
        available_slots = self.max_workers - active_count
        for _ in range(available_slots):
            message = self.task_queue.pop()
            if not message:
                break
            thought = self._find_thought(message.receiver_id)
            if thought:
                future = self._executor.submit(self._execute_task, message, thought)
                with self._lock:
                    self._active_tasks[message.message_id] = future
            else:
                self.result_queue.put(message.message_id, {
                    "success": False,
                    "error": f"Thought not found: {message.receiver_id}",
                    "message_id": message.message_id,
                })

    def _find_thought(self, thought_id: str):
        if thought_id in self.mini_thoughts:
            return self.mini_thoughts[thought_id]
        for thought in self.mini_thoughts.values():
            if thought.thought_type == thought_id or thought.id == thought_id:
                return thought
        return None

    def _execute_task(self, message: STWTPMessage, thought):
        try:
            thought.status = "executing"
            result = thought.execute(message.content)
            self.result_queue.put(message.message_id, {
                **result,
                "message_id": message.message_id,
                "sender_id": message.sender_id,
                "receiver_id": message.receiver_id,
            })
            self._stats["total_completed"] += 1
        except Exception as e:
            self.result_queue.put(message.message_id, {
                "success": False,
                "error": str(e),
                "message_id": message.message_id,
            })
            self._stats["total_failed"] += 1
        finally:
            with self._lock:
                self._active_tasks.pop(message.message_id, None)
            self._try_execute_next()

    def collect_results(self, message_ids: List[str], timeout: float = 30.0) -> List[Dict]:
        results = []
        for mid in message_ids:
            result = self.result_queue.get(mid, timeout=timeout)
            if result:
                results.append(result)
            else:
                results.append({"success": False, "error": "timeout", "message_id": mid})
                self._stats["total_timeout"] += 1
        return results

    def resolve_conflicts(self, results: List[Dict]) -> Dict:
        if not results:
            return {"success": False, "error": "No results to resolve"}
        if len(results) == 1:
            return results[0]
        successful = [r for r in results if r.get("success")]
        if not successful:
            return results[0]
        if len(successful) == 1:
            return successful[0]
        best = max(successful, key=lambda r: r.get("thought_weight", 0.5))
        return best

    def get_stats(self) -> Dict:
        return {
            **self._stats,
            "queue_size": self.task_queue.size(),
            "active_tasks": len(self._active_tasks),
            "max_workers": self.max_workers,
        }
