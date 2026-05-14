"""
LS3D-MCP 3D建模工具
记忆绑定式3D建模系统，与STW-TA架构完全兼容
"""

import os
import json
import time
import logging
from datetime import datetime
from typing import Dict, List, Optional, Any

import numpy as np

logger = logging.getLogger(__name__)

MODEL_STORAGE_PATH = "memory_3d_models"

try:
    import trimesh
    TRIMESH_AVAILABLE = True
except ImportError:
    TRIMESH_AVAILABLE = False
    logger.warning("trimesh not available, 3D modeling will be limited")

try:
    from pygltflib import GLTF2
    GLTF_AVAILABLE = True
except ImportError:
    GLTF_AVAILABLE = False
    logger.warning("pygltflib not available, glTF export will be limited")


class LS3DModel:
    """3D模型数据结构"""
    
    def __init__(self, model_id: str, name: str, logic_content: str, weight: float = 0.5):
        self.model_id = model_id
        self.name = name
        self.logic_content = logic_content
        self.weight = weight
        self.bind_thought_ids: List[str] = []
        self.logic_chain: List[str] = []
        self.created_at = datetime.now().isoformat()
        self.user_feedback: List[Dict] = []
        self.deduction_history: List[Dict] = []
        self.objects: List[Dict] = []
        self.file_path: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "model_unique_id": self.model_id,
            "model_name": self.name,
            "logic_content": self.logic_content,
            "weight": self.weight,
            "bind_thought_ids": self.bind_thought_ids,
            "logic_chain": self.logic_chain,
            "created_at": self.created_at,
            "user_feedback": self.user_feedback,
            "deduction_history": self.deduction_history,
            "objects": self.objects,
            "file_path": self.file_path
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'LS3DModel':
        model = cls(
            model_id=data.get("model_unique_id", ""),
            name=data.get("model_name", ""),
            logic_content=data.get("logic_content", ""),
            weight=data.get("weight", 0.5)
        )
        model.bind_thought_ids = data.get("bind_thought_ids", [])
        model.logic_chain = data.get("logic_chain", [])
        model.created_at = data.get("created_at", datetime.now().isoformat())
        model.user_feedback = data.get("user_feedback", [])
        model.deduction_history = data.get("deduction_history", [])
        model.objects = data.get("objects", [])
        model.file_path = data.get("file_path")
        return model


class LS3DBuilder:
    """3D模型构建器"""
    
    def __init__(self, storage_path: str = MODEL_STORAGE_PATH):
        self.storage_path = storage_path
        self.models: Dict[str, LS3DModel] = {}
        self._ensure_storage()
        self._load_models()
    
    def _ensure_storage(self):
        if not os.path.exists(self.storage_path):
            os.makedirs(self.storage_path)
    
    def _load_models(self):
        index_file = os.path.join(self.storage_path, "models_index.json")
        if os.path.exists(index_file):
            try:
                with open(index_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for model_id, model_data in data.items():
                        self.models[model_id] = LS3DModel.from_dict(model_data)
                logger.info(f"[LS3D] Loaded {len(self.models)} models")
            except Exception as e:
                logger.error(f"[LS3D] Failed to load models: {e}")
    
    def _save_models(self):
        index_file = os.path.join(self.storage_path, "models_index.json")
        try:
            data = {model_id: model.to_dict() for model_id, model in self.models.items()}
            with open(index_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"[LS3D] Failed to save models: {e}")
    
    def create_model(
        self, 
        name: str, 
        logic_content: str, 
        weight: float = 0.5,
        bind_thought_ids: List[str] = None
    ) -> LS3DModel:
        model_id = f"ls3d_{int(time.time()*1000)}"
        
        model = LS3DModel(model_id, name, logic_content, weight)
        model.bind_thought_ids = bind_thought_ids or []
        
        logic_nodes = self._parse_logic_content(logic_content)
        model.objects = self._generate_objects(logic_nodes, weight)
        model.logic_chain = [obj["name"] for obj in model.objects]
        
        if TRIMESH_AVAILABLE:
            model.file_path = self._export_gltf(model)
        
        self.models[model_id] = model
        self._save_models()
        
        logger.info(f"[LS3D] Created model: {model_id}")
        return model
    
    def _parse_logic_content(self, content: str) -> List[str]:
        separators = ["；", "。", "\n", ",", ";"]
        nodes = [content]
        
        for sep in separators:
            new_nodes = []
            for node in nodes:
                new_nodes.extend(node.split(sep))
            nodes = new_nodes
        
        return [n.strip() for n in nodes if n.strip()][:8]
    
    def _generate_objects(self, logic_nodes: List[str], weight: float) -> List[Dict]:
        objects = []
        
        core_size = 1.0 + weight
        objects.append({
            "name": "logic_core",
            "type": "sphere",
            "position": [0, 0, 0],
            "scale": [core_size, core_size, core_size],
            "color": "#00ff88",
            "logic": "核心逻辑"
        })
        
        for idx, node in enumerate(logic_nodes):
            angle = (idx / max(len(logic_nodes), 1)) * 2 * np.pi
            radius = 2.5 + weight
            x = radius * np.cos(angle)
            z = radius * np.sin(angle)
            
            objects.append({
                "name": f"logic_node_{idx}",
                "type": "box",
                "position": [float(x), 0, float(z)],
                "scale": [0.8, 0.8, 0.8],
                "color": self._get_node_color(idx),
                "logic": node[:50]
            })
        
        return objects
    
    def _get_node_color(self, index: int) -> str:
        colors = ["#ff6b6b", "#4ecdc4", "#45b7d1", "#96ceb4", "#ffeaa7", "#dfe6e9", "#a29bfe", "#fd79a8"]
        return colors[index % len(colors)]
    
    def _export_gltf(self, model: LS3DModel) -> Optional[str]:
        if not TRIMESH_AVAILABLE:
            return None
        
        try:
            scene = trimesh.Scene()
            
            for obj in model.objects:
                if obj["type"] == "sphere":
                    mesh = trimesh.creation.icosphere(radius=1.0, subdivisions=2)
                else:
                    mesh = trimesh.creation.box(extents=[1, 1, 1])
                
                scale = obj.get("scale", [1, 1, 1])
                mesh.apply_scale(scale)
                
                position = obj.get("position", [0, 0, 0])
                mesh.apply_translation(position)
                
                color_hex = obj.get("color", "#ffffff")
                try:
                    r = int(color_hex[1:3], 16) / 255
                    g = int(color_hex[3:5], 16) / 255
                    b = int(color_hex[5:7], 16) / 255
                    mesh.visual = trimesh.visual.ColorVisuals(
                        mesh, 
                        vertex_colors=[[int(r*255), int(g*255), int(b*255), 255]] * len(mesh.vertices)
                    )
                except:
                    pass
                
                scene.add_geometry(mesh, node_name=obj["name"])
            
            file_path = os.path.join(self.storage_path, f"{model.model_id}.gltf")
            scene.export(file_path, file_type="gltf")
            
            if GLTF_AVAILABLE:
                gltf = GLTF2().load(file_path)
                gltf.extras = model.to_dict()
                gltf.save(file_path)
            
            return file_path
            
        except Exception as e:
            logger.error(f"[LS3D] Failed to export glTF: {e}")
            return None
    
    def get_model(self, model_id: str) -> Optional[LS3DModel]:
        return self.models.get(model_id)
    
    def list_models(self) -> List[Dict]:
        return [
            {
                "id": model.model_id,
                "name": model.name,
                "weight": model.weight,
                "created_at": model.created_at,
                "objects_count": len(model.objects)
            }
            for model in self.models.values()
        ]
    
    def update_model(
        self, 
        model_id: str, 
        update_content: str,
        new_weight: float = None,
        new_bind_thought_ids: List[str] = None
    ) -> Optional[LS3DModel]:
        model = self.models.get(model_id)
        if not model:
            return None
        
        if new_weight is not None:
            model.weight = new_weight
        
        if new_bind_thought_ids:
            model.bind_thought_ids = list(set(model.bind_thought_ids + new_bind_thought_ids))
        
        model.user_feedback.append({
            "timestamp": datetime.now().isoformat(),
            "content": update_content
        })
        
        if new_weight is not None:
            model.objects = self._generate_objects(
                [obj.get("logic", "") for obj in model.objects[1:]],
                new_weight
            )
            if TRIMESH_AVAILABLE:
                model.file_path = self._export_gltf(model)
        
        self._save_models()
        return model
    
    def add_deduction(
        self, 
        model_id: str, 
        goal: str, 
        result: str
    ) -> Optional[LS3DModel]:
        model = self.models.get(model_id)
        if not model:
            return None
        
        model.deduction_history.append({
            "timestamp": datetime.now().isoformat(),
            "goal": goal,
            "result": result
        })
        
        self._save_models()
        return model
    
    def delete_model(self, model_id: str) -> bool:
        if model_id not in self.models:
            return False
        
        model = self.models[model_id]
        
        if model.file_path and os.path.exists(model.file_path):
            try:
                os.remove(model.file_path)
            except:
                pass
        
        del self.models[model_id]
        self._save_models()
        return True


class LS3DSkills:
    """LS3D技能类 - 集成到技能管理器"""
    
    def __init__(self, thought_stream=None):
        self.name = "3D Modeling"
        self.description = "3D建模：创建逻辑模型、推演记忆、可视化思维结构"
        self.available = TRIMESH_AVAILABLE
        self.thought_stream = thought_stream
        self.builder = LS3DBuilder() if TRIMESH_AVAILABLE else None
    
    def create_model(
        self, 
        name: str, 
        logic_content: str, 
        weight: float = 0.5,
        bind_thought_ids: List[str] = None
    ) -> Dict:
        if not self.available:
            return {"error": "3D modeling not available", "success": False}
        
        if self.thought_stream:
            self.thought_stream.think(f"Creating 3D model: {name}", "create")
        
        try:
            model = self.builder.create_model(name, logic_content, weight, bind_thought_ids)
            
            if self.thought_stream:
                self.thought_stream.create(f"Model created: {model.model_id}")
            
            return {
                "success": True,
                "model_id": model.model_id,
                "model_name": model.name,
                "objects_count": len(model.objects),
                "file_path": model.file_path
            }
        except Exception as e:
            return {"error": str(e), "success": False}
    
    def get_model(self, model_id: str) -> Dict:
        if not self.available:
            return {"error": "3D modeling not available", "success": False}
        
        model = self.builder.get_model(model_id)
        if not model:
            return {"error": f"Model not found: {model_id}", "success": False}
        
        return {
            "success": True,
            "model": model.to_dict()
        }
    
    def list_models(self) -> Dict:
        if not self.available:
            return {"error": "3D modeling not available", "success": False}
        
        return {
            "success": True,
            "models": self.builder.list_models()
        }
    
    def update_model(
        self, 
        model_id: str, 
        update_content: str,
        weight: float = None,
        bind_thought_ids: List[str] = None
    ) -> Dict:
        if not self.available:
            return {"error": "3D modeling not available", "success": False}
        
        if self.thought_stream:
            self.thought_stream.think(f"Updating model: {model_id}", "create")
        
        model = self.builder.update_model(model_id, update_content, weight, bind_thought_ids)
        if not model:
            return {"error": f"Model not found: {model_id}", "success": False}
        
        return {
            "success": True,
            "model_id": model.model_id,
            "message": "Model updated successfully"
        }
    
    def run_deduction(
        self, 
        model_id: str, 
        goal: str, 
        result: str
    ) -> Dict:
        if not self.available:
            return {"error": "3D modeling not available", "success": False}
        
        if self.thought_stream:
            self.thought_stream.think(f"Running deduction: {goal}", "thinking")
        
        model = self.builder.add_deduction(model_id, goal, result)
        if not model:
            return {"error": f"Model not found: {model_id}", "success": False}
        
        return {
            "success": True,
            "model_id": model.model_id,
            "deduction_added": True
        }
    
    def delete_model(self, model_id: str) -> Dict:
        if not self.available:
            return {"error": "3D modeling not available", "success": False}
        
        success = self.builder.delete_model(model_id)
        return {
            "success": success,
            "model_id": model_id
        }
    
    def get_model_scene(self, model_id: str) -> Dict:
        if not self.available:
            return {"error": "3D modeling not available", "success": False}
        
        model = self.builder.get_model(model_id)
        if not model:
            return {"error": f"Model not found: {model_id}", "success": False}
        
        return {
            "success": True,
            "scene": {
                "objects": model.objects,
                "metadata": model.to_dict()
            }
        }


def create_ls3d_skill(thought_stream=None):
    """创建LS3D技能实例"""
    return LS3DSkills(thought_stream)
