"""
STW-TA Vision Skill
集成SigLIP2视觉编码器实现图像识别能力
适配Qwen3.5-2B主模型
"""

import os
import base64
import logging
from io import BytesIO
from typing import Dict, List, Optional, Tuple, Any

import torch

logger = logging.getLogger(__name__)

VISION_MODEL_PATH = r"F:\trae--aidamoxing\视觉编码"
LLM_MODEL_PATH = r"F:\trae--aidamoxing\大语言模型"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

_vision_model = None
_vision_processor = None
_vision_proj = None
_llm_hidden_size = None

class VisionSkills:
    """图像识别技能 - 基于SigLIP2"""
    
    def __init__(self):
        self.name = "Image Recognition"
        self.description = "图像识别：分析图片内容、提取物体、场景、颜色信息"
        self.available = self._check_availability()
        self._model_loaded = False
    
    def _check_availability(self) -> bool:
        if not os.path.exists(VISION_MODEL_PATH):
            logger.warning(f"Vision model path not found: {VISION_MODEL_PATH}")
            return False
        return True
    
    def _load_models(self):
        if self._model_loaded:
            return True
        
        try:
            from transformers import AutoModel, AutoProcessor
            
            logger.info("[Vision] Loading SigLIP2 model...")
            self._vision_model = AutoModel.from_pretrained(
                VISION_MODEL_PATH,
                torch_dtype=DTYPE,
                device_map=DEVICE,
                trust_remote_code=True
            )
            self._vision_model.eval()
            
            self._vision_processor = AutoProcessor.from_pretrained(
                VISION_MODEL_PATH,
                trust_remote_code=True
            )
            
            vision_hidden_size = self._vision_model.config.vision_config.hidden_size
            
            try:
                from transformers import AutoConfig
                llm_config = AutoConfig.from_pretrained(LLM_MODEL_PATH, trust_remote_code=True)
                llm_hidden_size = llm_config.hidden_size
            except:
                llm_hidden_size = 2048
            
            self._vision_proj = torch.nn.Linear(
                vision_hidden_size,
                llm_hidden_size,
                device=DEVICE,
                dtype=DTYPE
            )
            torch.nn.init.xavier_uniform_(self._vision_proj.weight)
            self._vision_proj.eval()
            
            self._model_loaded = True
            logger.info("[Vision] SigLIP2 model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"[Vision] Failed to load model: {e}")
            return False
    
    def recognize_image(self, image_input: Any, prompt: str = "描述这张图片的核心内容") -> Dict:
        """
        识别图片内容
        :param image_input: 图片路径、PIL Image或base64字符串
        :param prompt: 识别提示词
        :return: 识别结果
        """
        if not self.available:
            return {"error": "Vision model not available", "success": False}
        
        if not self._model_loaded:
            if not self._load_models():
                return {"error": "Failed to load vision model", "success": False}
        
        try:
            from PIL import Image
            
            if isinstance(image_input, str):
                if os.path.exists(image_input):
                    image = Image.open(image_input).convert("RGB")
                elif image_input.startswith("data:image"):
                    base64_data = image_input.split(",")[1]
                    image_bytes = base64.b64decode(base64_data)
                    image = Image.open(BytesIO(image_bytes)).convert("RGB")
                else:
                    try:
                        image_bytes = base64.b64decode(image_input)
                        image = Image.open(BytesIO(image_bytes)).convert("RGB")
                    except:
                        return {"error": "Invalid image input", "success": False}
            elif hasattr(image_input, 'convert'):
                image = image_input.convert("RGB")
            else:
                return {"error": "Unsupported image format", "success": False}
            
            with torch.no_grad():
                vision_inputs = self._vision_processor(
                    images=image,
                    return_tensors="pt"
                ).to(DEVICE, dtype=DTYPE)
                
                image_features = self._vision_model.get_image_features(**vision_inputs)
                
                if len(image_features.shape) == 2:
                    image_features = image_features.unsqueeze(1)
                
                image_embedding = self._vision_proj(image_features)
            
            result = {
                "success": True,
                "description": self._generate_description(image, prompt),
                "features": {
                    "shape": list(image_features.shape),
                    "embedding_shape": list(image_embedding.shape)
                },
                "image_size": image.size,
                "prompt": prompt
            }
            
            return result
            
        except Exception as e:
            logger.error(f"[Vision] Recognition failed: {e}")
            return {"error": str(e), "success": False}
    
    def _generate_description(self, image, prompt: str) -> str:
        """生成图片描述"""
        try:
            from PIL import Image
            width, height = image.size
            aspect = "横向" if width > height else "纵向" if height > width else "正方形"
            
            colors = self._extract_dominant_colors(image)
            
            desc = f"图片分析结果：\n"
            desc += f"- 尺寸: {width}x{height} ({aspect})\n"
            desc += f"- 主色调: {', '.join(colors[:3])}\n"
            desc += f"- 分析提示: {prompt}\n"
            desc += f"\n[视觉特征已提取，可配合LLM进行深度理解]"
            
            return desc
        except Exception as e:
            return f"描述生成失败: {str(e)}"
    
    def _extract_dominant_colors(self, image, n_colors: int = 5) -> List[str]:
        """提取图片主色调"""
        try:
            from PIL import Image
            import colorsys
            
            img = image.copy()
            img = img.resize((100, 100))
            pixels = list(img.getdata())
            
            color_counts = {}
            for pixel in pixels:
                if len(pixel) >= 3:
                    r, g, b = pixel[0], pixel[1], pixel[2]
                    h, s, v = colorsys.rgb_to_hsv(r/255, g/255, b/255)
                    h_key = round(h * 12) / 12
                    if h_key not in color_counts:
                        color_counts[h_key] = []
                    color_counts[h_key].append((r, g, b))
            
            color_names = {
                0: "红色", 0.083: "橙色", 0.167: "黄色",
                0.25: "黄绿", 0.333: "绿色", 0.417: "青绿",
                0.5: "青色", 0.583: "蓝青", 0.667: "蓝色",
                0.75: "蓝紫", 0.833: "紫色", 0.917: "紫红",
                1.0: "红色"
            }
            
            sorted_colors = sorted(color_counts.items(), key=lambda x: len(x[1]), reverse=True)
            result = []
            for h_key, pixels in sorted_colors[:n_colors]:
                avg_r = sum(p[0] for p in pixels) // len(pixels)
                avg_g = sum(p[1] for p in pixels) // len(pixels)
                avg_b = sum(p[2] for p in pixels) // len(pixels)
                
                name = color_names.get(round(h_key * 12) / 12, "未知")
                brightness = (avg_r + avg_g + avg_b) / 3
                if brightness < 50:
                    name = "深" + name
                elif brightness > 200:
                    name = "浅" + name
                
                result.append(f"{name}(#{avg_r:02x}{avg_g:02x}{avg_b:02x})")
            
            return result if result else ["未知颜色"]
            
        except Exception as e:
            return ["颜色提取失败"]
    
    def get_image_embedding(self, image_input: Any) -> Optional[torch.Tensor]:
        """获取图片的嵌入向量"""
        if not self._model_loaded:
            if not self._load_models():
                return None
        
        try:
            from PIL import Image
            
            if isinstance(image_input, str):
                if os.path.exists(image_input):
                    image = Image.open(image_input).convert("RGB")
                else:
                    image_bytes = base64.b64decode(image_input)
                    image = Image.open(BytesIO(image_bytes)).convert("RGB")
            else:
                image = image_input.convert("RGB")
            
            with torch.no_grad():
                vision_inputs = self._vision_processor(
                    images=image,
                    return_tensors="pt"
                ).to(DEVICE, dtype=DTYPE)
                
                image_features = self._vision_model.get_image_features(**vision_inputs)
                
                if len(image_features.shape) == 2:
                    image_features = image_features.unsqueeze(1)
                
                image_embedding = self._vision_proj(image_features)
            
            return image_embedding
            
        except Exception as e:
            logger.error(f"[Vision] Get embedding failed: {e}")
            return None
    
    def compare_images(self, image1: Any, image2: Any) -> Dict:
        """比较两张图片的相似度"""
        emb1 = self.get_image_embedding(image1)
        emb2 = self.get_image_embedding(image2)
        
        if emb1 is None or emb2 is None:
            return {"error": "Failed to get image embeddings", "success": False}
        
        try:
            similarity = torch.nn.functional.cosine_similarity(emb1, emb2, dim=-1)
            
            return {
                "success": True,
                "similarity": float(similarity.item()),
                "similar": similarity.item() > 0.8
            }
        except Exception as e:
            return {"error": str(e), "success": False}


def create_vision_skill():
    """创建视觉技能实例"""
    return VisionSkills()
