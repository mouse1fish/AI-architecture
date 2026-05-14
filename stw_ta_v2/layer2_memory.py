"""
STW-TA 2.0 第二层：时空永久记忆存储层
四级冷热分层存储、多模态语义索引、自动清理、加密备份、增量写入
"""

import os
import json
import time
import hashlib
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict

logger = logging.getLogger("STW-TA")


class MemoryItem:
    def __init__(
        self,
        content: str,
        modality: str = "text",
        tags: List[str] = None,
        weight: float = 0.2,
        semantic_vector: List[float] = None,
        metadata: Dict = None,
    ):
        self.id = f"mem_{int(time.time()*1000)}_{hashlib.md5(content.encode()).hexdigest()[:8]}"
        self.content = content
        self.modality = modality
        self.tags = tags or []
        self.weight = weight
        self.semantic_vector = semantic_vector or []
        self.metadata = metadata or {}
        self.created_at = datetime.now().isoformat()
        self.last_accessed = datetime.now().isoformat()
        self.access_count = 0
        self.tier = "hot"
        self.parent_ids: List[str] = []
        self.child_ids: List[str] = []

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "content": self.content,
            "modality": self.modality,
            "tags": self.tags,
            "weight": self.weight,
            "semantic_vector": self.semantic_vector[:50] if self.semantic_vector else [],
            "metadata": self.metadata,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "access_count": self.access_count,
            "tier": self.tier,
            "parent_ids": self.parent_ids,
            "child_ids": self.child_ids,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "MemoryItem":
        item = cls(
            content=data.get("content", ""),
            modality=data.get("modality", "text"),
            tags=data.get("tags", []),
            weight=data.get("weight", 0.2),
            semantic_vector=data.get("semantic_vector", []),
            metadata=data.get("metadata", {}),
        )
        item.id = data.get("id", item.id)
        item.created_at = data.get("created_at", item.created_at)
        item.last_accessed = data.get("last_accessed", item.last_accessed)
        item.access_count = data.get("access_count", 0)
        item.tier = data.get("tier", "hot")
        item.parent_ids = data.get("parent_ids", [])
        item.child_ids = data.get("child_ids", [])
        return item


class MemoryTier:
    HOT = "hot"
    WARM = "warm"
    COLD = "cold"
    ARCHIVE = "archive"

    TIER_CONFIG = {
        HOT: {"max_age_days": 1, "max_items": 200, "decay_rate": 0.01},
        WARM: {"max_age_days": 30, "max_items": 2000, "decay_rate": 0.005},
        COLD: {"max_age_days": 365, "max_items": 10000, "decay_rate": 0.001},
        ARCHIVE: {"max_age_days": None, "max_items": None, "decay_rate": 0.0},
    }


class SemanticIndex:
    def __init__(self, index_path: Path):
        self.index_path = index_path
        self.index_path.mkdir(parents=True, exist_ok=True)
        self._keyword_index: Dict[str, List[str]] = defaultdict(list)
        self._tag_index: Dict[str, List[str]] = defaultdict(list)
        self._modality_index: Dict[str, List[str]] = defaultdict(list)
        self._vector_index_path = index_path / "vectors.json"
        self._vectors: Dict[str, List[float]] = {}
        self._load()

    def _load(self):
        idx_path = self.index_path / "keyword_index.json"
        if idx_path.exists():
            with open(idx_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self._keyword_index = defaultdict(list, data.get("keywords", {}))
                self._tag_index = defaultdict(list, data.get("tags", {}))
                self._modality_index = defaultdict(list, data.get("modalities", {}))
        if self._vector_index_path.exists():
            with open(self._vector_index_path, "r", encoding="utf-8") as f:
                self._vectors = json.load(f)

    def _save(self):
        idx_path = self.index_path / "keyword_index.json"
        with open(idx_path, "w", encoding="utf-8") as f:
            json.dump({
                "keywords": dict(self._keyword_index),
                "tags": dict(self._tag_index),
                "modalities": dict(self._modality_index),
            }, f, ensure_ascii=False)
        with open(self._vector_index_path, "w", encoding="utf-8") as f:
            json.dump(self._vectors, f)

    def add(self, item: MemoryItem):
        words = item.content.lower().split()
        for word in words[:20]:
            if len(word) > 1:
                self._keyword_index[word].append(item.id)
        for tag in item.tags:
            self._tag_index[tag.lower()].append(item.id)
        self._modality_index[item.modality].append(item.id)
        if item.semantic_vector:
            self._vectors[item.id] = item.semantic_vector
        self._save()

    def remove(self, item_id: str):
        for key in self._keyword_index:
            self._keyword_index[key] = [x for x in self._keyword_index[key] if x != item_id]
        for key in self._tag_index:
            self._tag_index[key] = [x for x in self._tag_index[key] if x != item_id]
        for key in self._modality_index:
            self._modality_index[key] = [x for x in self._modality_index[key] if x != item_id]
        self._vectors.pop(item_id, None)
        self._save()

    def search_by_keyword(self, query: str, limit: int = 10) -> List[str]:
        query_lower = query.lower()
        scores: Dict[str, float] = defaultdict(float)
        for word in query_lower.split():
            for key in self._keyword_index:
                if word in key:
                    for item_id in self._keyword_index[key]:
                        scores[item_id] += 1.0
        for tag in self._tag_index:
            if query_lower in tag:
                for item_id in self._tag_index[tag]:
                    scores[item_id] += 2.0
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [item_id for item_id, _ in sorted_items[:limit]]

    def search_by_vector(self, query_vector: List[float], limit: int = 10) -> List[Tuple[str, float]]:
        if not query_vector or not self._vectors:
            return []
        results = []
        for item_id, vec in self._vectors.items():
            if len(vec) == len(query_vector):
                sim = self._cosine_similarity(query_vector, vec)
                if sim > 0.1:
                    results.append((item_id, sim))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:limit]

    def search_by_modality(self, modality: str) -> List[str]:
        return self._modality_index.get(modality, [])

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)


class HierarchicalMemoryStore:
    def __init__(self, storage_paths: Dict[str, Path]):
        self.paths = storage_paths
        self.tiers: Dict[str, Dict[str, MemoryItem]] = {
            MemoryTier.HOT: {},
            MemoryTier.WARM: {},
            MemoryTier.COLD: {},
            MemoryTier.ARCHIVE: {},
        }
        self.semantic_index = SemanticIndex(storage_paths.get("semantic_index", Path("semantic_index")))
        self._lock = threading.RLock()
        self._load_all()

    def _tier_path(self, tier: str) -> Path:
        return self.paths.get(tier, Path(tier))

    def _load_all(self):
        for tier in [MemoryTier.HOT, MemoryTier.WARM, MemoryTier.COLD, MemoryTier.ARCHIVE]:
            tier_path = self._tier_path(tier)
            tier_path.mkdir(parents=True, exist_ok=True)
            for f in tier_path.glob("mem_*.json"):
                try:
                    with open(f, "r", encoding="utf-8") as fp:
                        data = json.load(fp)
                        item = MemoryItem.from_dict(data)
                        self.tiers[tier][item.id] = item
                except Exception as e:
                    logger.warning(f"Failed to load memory {f}: {e}")
        logger.info(f"[Memory] Loaded: hot={len(self.tiers[MemoryTier.HOT])} warm={len(self.tiers[MemoryTier.WARM])} cold={len(self.tiers[MemoryTier.COLD])} archive={len(self.tiers[MemoryTier.ARCHIVE])}")

    def _save_item(self, item: MemoryItem):
        tier_path = self._tier_path(item.tier)
        tier_path.mkdir(parents=True, exist_ok=True)
        file_path = tier_path / f"{item.id}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(item.to_dict(), f, ensure_ascii=False, indent=2)

    def _delete_item_file(self, item: MemoryItem):
        tier_path = self._tier_path(item.tier)
        file_path = tier_path / f"{item.id}.json"
        if file_path.exists():
            file_path.unlink()

    def add(
        self,
        content: str,
        modality: str = "text",
        tags: List[str] = None,
        weight: float = 0.2,
        semantic_vector: List[float] = None,
        metadata: Dict = None,
    ) -> MemoryItem:
        with self._lock:
            item = MemoryItem(
                content=content,
                modality=modality,
                tags=tags,
                weight=weight,
                semantic_vector=semantic_vector,
                metadata=metadata,
            )
            item.tier = MemoryTier.HOT
            self.tiers[MemoryTier.HOT][item.id] = item
            self._save_item(item)
            self.semantic_index.add(item)
            return item

    def get(self, item_id: str) -> Optional[MemoryItem]:
        with self._lock:
            for tier in self.tiers.values():
                if item_id in tier:
                    item = tier[item_id]
                    item.access_count += 1
                    item.last_accessed = datetime.now().isoformat()
                    item.weight = min(item.weight + 0.05, 2.0)
                    self._save_item(item)
                    return item
        return None

    def search(self, query: str, limit: int = 5, modality: str = None) -> List[MemoryItem]:
        with self._lock:
            item_ids = self.semantic_index.search_by_keyword(query, limit * 3)
            results = []
            for item_id in item_ids:
                item = self.get(item_id)
                if item:
                    if modality and item.modality != modality:
                        continue
                    results.append(item)
                if len(results) >= limit:
                    break
            return results

    def search_by_vector(self, query_vector: List[float], limit: int = 5) -> List[MemoryItem]:
        with self._lock:
            vector_results = self.semantic_index.search_by_vector(query_vector, limit * 2)
            results = []
            for item_id, score in vector_results:
                item = self.get(item_id)
                if item:
                    results.append(item)
                if len(results) >= limit:
                    break
            return results

    def decay(self, rate: float = None):
        with self._lock:
            for tier_name, items in self.tiers.items():
                config = MemoryTier.TIER_CONFIG[tier_name]
                decay_rate = rate or config["decay_rate"]
                for item in items.values():
                    item.weight = max(-1.0, item.weight - decay_rate)
                    self._save_item(item)

    def cleanup(self, threshold: float = -1.0) -> int:
        with self._lock:
            deleted = 0
            for tier_name in list(self.tiers.keys()):
                to_delete = [
                    item_id for item_id, item in self.tiers[tier_name].items()
                    if item.weight <= threshold
                ]
                for item_id in to_delete:
                    item = self.tiers[tier_name].pop(item_id)
                    self._delete_item_file(item)
                    self.semantic_index.remove(item_id)
                    deleted += 1
            if deleted > 0:
                logger.info(f"[Memory] Cleaned up {deleted} memories below weight {threshold}")
            return deleted

    def demote(self):
        with self._lock:
            now = datetime.now()
            self._demote_tier(MemoryTier.HOT, MemoryTier.WARM, timedelta(days=1))
            self._demote_tier(MemoryTier.WARM, MemoryTier.COLD, timedelta(days=30))
            self._demote_tier(MemoryTier.COLD, MemoryTier.ARCHIVE, timedelta(days=365))

    def _demote_tier(self, from_tier: str, to_tier: str, max_age: timedelta):
        now = datetime.now()
        config = MemoryTier.TIER_CONFIG[from_tier]
        max_items = config.get("max_items", 1000)
        to_demote = []
        for item_id, item in list(self.tiers[from_tier].items()):
            try:
                last_accessed = datetime.fromisoformat(item.last_accessed)
                if now - last_accessed > max_age:
                    to_demote.append(item_id)
            except Exception:
                pass
        if len(self.tiers[from_tier]) - len(to_demote) > max_items:
            sorted_items = sorted(
                self.tiers[from_tier].items(),
                key=lambda x: x[1].weight
            )
            excess = len(self.tiers[from_tier]) - max_items
            for item_id, _ in sorted_items[:excess]:
                if item_id not in to_demote:
                    to_demote.append(item_id)
        for item_id in to_demote:
            item = self.tiers[from_tier].pop(item_id)
            self._delete_item_file(item)
            item.tier = to_tier
            self.tiers[to_tier][item_id] = item
            self._save_item(item)
        if to_demote:
            logger.info(f"[Memory] Demoted {len(to_demote)} items from {from_tier} to {to_tier}")

    def get_stats(self) -> Dict:
        stats = {}
        for tier_name, items in self.tiers.items():
            stats[tier_name] = {
                "count": len(items),
                "avg_weight": sum(i.weight for i in items.values()) / max(len(items), 1),
                "modalities": defaultdict(int),
            }
            for item in items.values():
                stats[tier_name]["modalities"][item.modality] += 1
            stats[tier_name]["modalities"] = dict(stats[tier_name]["modalities"])
        return stats

    def build_memory_prompt(self, query: str, limit: int = 3) -> str:
        memories = self.search(query, limit=limit)
        if not memories:
            return ""
        prompt = "[Related Memories]\n"
        for i, mem in enumerate(memories):
            prompt += f"{i+1}. [{mem.modality}] {mem.content[:150]}\n"
        return prompt + "\n"
