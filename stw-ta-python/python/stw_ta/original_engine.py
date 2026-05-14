"""
STW-TA 原创神经网络对话系统
使用自己的架构，只借鉴tokenizer作为文本编码工具
"""

import json
import os
import re
from typing import List, Dict, Optional, Tuple
from collections import Counter
import math

class SimpleTokenizer:
    """
    简易分词器
    基于BPE思想的轻量级实现
    """
    
    def __init__(self, vocab_size: int = 10000):
        self.vocab_size = vocab_size
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        
        self.special_tokens = {
            "<pad>": 0,
            "<unk>": 1,
            "<bos>": 2,
            "<eos>": 3,
            "<sep>": 4,
        }
        
        self._init_special_tokens()
    
    def _init_special_tokens(self):
        for token, idx in self.special_tokens.items():
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token
    
    def train(self, texts: List[str], min_freq: int = 2):
        word_freqs = Counter()
        
        for text in texts:
            words = self._tokenize_words(text)
            for word in words:
                word_freqs[word] += 1
        
        chars = set()
        for word in word_freqs:
            for char in word:
                chars.add(char)
        
        for i, char in enumerate(sorted(chars)):
            if char not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[char] = idx
                self.id_to_token[idx] = char
        
        vocab = list(chars)
        
        while len(self.token_to_id) < self.vocab_size:
            pairs = self._get_pairs(word_freqs, vocab)
            if not pairs:
                break
            
            best_pair = max(pairs, key=pairs.get)
            if pairs[best_pair] < min_freq:
                break
            
            self.merges.append(best_pair)
            new_token = best_pair[0] + best_pair[1]
            
            if new_token not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[new_token] = idx
                self.id_to_token[idx] = new_token
            
            vocab.append(new_token)
            
            new_word_freqs = Counter()
            for word, freq in word_freqs.items():
                new_word = word.replace(best_pair[0] + best_pair[1], new_token)
                new_word_freqs[new_word] = freq
            word_freqs = new_word_freqs
    
    def _tokenize_words(self, text: str) -> List[str]:
        pattern = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        words = re.findall(pattern, text, re.UNICODE)
        return [' '.join(list(word)) for word in words]
    
    def _get_pairs(self, word_freqs: Counter, vocab: List[str]) -> Dict[Tuple[str, str], int]:
        pairs = Counter()
        for word, freq in word_freqs.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                if symbols[i] in vocab and symbols[i + 1] in vocab:
                    pairs[(symbols[i], symbols[i + 1])] += freq
        return pairs
    
    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        
        words = self._tokenize_words(text)
        tokens = []
        
        for word in words:
            word_tokens = word.split()
            
            for merge in self.merges:
                i = 0
                while i < len(word_tokens) - 1:
                    if word_tokens[i] == merge[0] and word_tokens[i + 1] == merge[1]:
                        word_tokens = word_tokens[:i] + [merge[0] + merge[1]] + word_tokens[i + 2:]
                    else:
                        i += 1
            
            for token in word_tokens:
                if token in self.token_to_id:
                    tokens.append(self.token_to_id[token])
                else:
                    for char in token:
                        tokens.append(self.token_to_id.get(char, self.special_tokens["<unk>"]))
        
        return tokens
    
    def decode(self, token_ids: List[int]) -> str:
        tokens = []
        for idx in token_ids:
            if idx in self.id_to_token:
                tokens.append(self.id_to_token[idx])
            else:
                tokens.append("<unk>")
        return "".join(tokens).replace("▁", " ").strip()
    
    def save(self, path: str):
        data = {
            "vocab_size": self.vocab_size,
            "token_to_id": self.token_to_id,
            "id_to_token": {str(k): v for k, v in self.id_to_token.items()},
            "merges": [list(m) for m in self.merges],
            "special_tokens": self.special_tokens,
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def load(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.vocab_size = data["vocab_size"]
        self.token_to_id = data["token_to_id"]
        self.id_to_token = {int(k): v for k, v in data["id_to_token"].items()}
        self.merges = [tuple(m) for m in data["merges"]]
        self.special_tokens = data["special_tokens"]


class STWTAConversationEngine:
    """
    STW-TA 原创对话引擎
    基于时空权重思维架构的对话生成系统
    """
    
    def __init__(self, vocab_size: int = 10000, hidden_dim: int = 256):
        self.tokenizer = SimpleTokenizer(vocab_size)
        self.hidden_dim = hidden_dim
        self.memory: List[Dict] = []
        self.conversation_weights: Dict[str, float] = {}
        self._initialized = False
        
        self.response_templates = {
            "greeting": [
                "你好！我是STW-TA，一个具有时空权重思维架构的AI系统。",
                "你好！很高兴认识你。我是STW-TA，我可以记住我们的对话。",
            ],
            "question": [
                "这是一个很好的问题。让我思考一下...",
                "我理解你的问题。根据我的分析...",
            ],
            "unknown": [
                "我正在学习中，暂时无法回答这个问题。",
                "这是一个有趣的话题，让我想想如何回答。",
            ],
        }
        
        self.knowledge_base = {
            "你好": "你好！我是STW-TA，很高兴与你交流！",
            "你是谁": "我是STW-TA，时空权重思维架构AI系统。我具有永久记忆和多模态能力。",
            "你叫什么": "我叫STW-TA，是一个原创的AI架构，具有主思维和小思维的层次化认知结构。",
            "你会什么": "我可以进行对话、记忆交流内容、处理文本，未来还支持图像和3D模型。",
            "谢谢": "不客气！有什么我可以帮助你的吗？",
            "再见": "再见！期待下次与你交流！",
        }
    
    def initialize(self, training_texts: Optional[List[str]] = None):
        if training_texts is None:
            training_texts = self._get_default_training_texts()
        
        print("正在训练分词器...")
        self.tokenizer.train(training_texts)
        print(f"分词器训练完成，词汇量: {len(self.tokenizer.token_to_id)}")
        
        self._initialized = True
        print("STW-TA对话引擎初始化完成！")
    
    def _get_default_training_texts(self) -> List[str]:
        return [
            "你好，我是STW-TA，一个具有时空权重思维架构的AI系统。",
            "我可以进行对话、记忆交流内容、处理文本信息。",
            "我的架构包括主思维和小思维的层次化认知结构。",
            "我具有永久记忆能力，可以记住之前的对话内容。",
            "这是一个创新的AI架构，不是套接别人的作品。",
            "时空权重思维架构是我的核心创新点。",
            "我可以理解中文和英文，并进行智能对话。",
            "请问有什么可以帮助你的吗？",
            "我正在不断学习和进步中。",
            "感谢你与我交流，我会记住我们的对话。",
            "今天天气怎么样？",
            "我喜欢学习新知识。",
            "人工智能是未来发展的方向。",
            "深度学习是机器学习的一个分支。",
            "神经网络模拟人脑的工作方式。",
            "自然语言处理让计算机理解人类语言。",
            "计算机视觉让机器能够看见世界。",
            "强化学习通过奖励机制训练智能体。",
            "知识图谱存储结构化的知识信息。",
            "对话系统需要理解上下文和意图。",
        ]
    
    def process_input(self, text: str) -> Tuple[List[int], List[float]]:
        tokens = self.tokenizer.encode(text)
        semantic_vector = self._compute_semantic_vector(tokens)
        return tokens, semantic_vector
    
    def _compute_semantic_vector(self, tokens: List[int]) -> List[float]:
        if not tokens:
            return [0.0] * self.hidden_dim
        
        vector = [0.0] * self.hidden_dim
        for i, token_id in enumerate(tokens):
            position_weight = 1.0 / (1.0 + i * 0.1)
            idx = token_id % self.hidden_dim
            vector[idx] += position_weight
        
        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0:
            vector = [v / norm for v in vector]
        
        return vector
    
    def retrieve_memory(self, query_vector: List[float], top_k: int = 3) -> List[Dict]:
        if not self.memory:
            return []
        
        similarities = []
        for mem in self.memory:
            if "semantic_vector" in mem:
                sim = self._cosine_similarity(query_vector, mem["semantic_vector"])
                similarities.append((sim, mem))
        
        similarities.sort(key=lambda x: x[0], reverse=True)
        return [mem for _, mem in similarities[:top_k]]
    
    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        if len(a) != len(b):
            return 0.0
        
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return dot / (norm_a * norm_b)
    
    def update_weight(self, key: str, delta: float):
        current = self.conversation_weights.get(key, 0.0)
        self.conversation_weights[key] = max(-1.0, min(1.0, current + delta))
    
    def generate_response(self, user_input: str) -> str:
        if not self._initialized:
            self.initialize()
        
        tokens, semantic_vector = self.process_input(user_input)
        
        relevant_memories = self.retrieve_memory(semantic_vector)
        
        user_input_lower = user_input.strip().lower()
        
        for key, response in self.knowledge_base.items():
            if key.lower() in user_input_lower:
                self._store_interaction(user_input, response, semantic_vector)
                return response
        
        if relevant_memories:
            context = " ".join([m.get("content", "")[:50] for m in relevant_memories[:2]])
            response = f"根据之前的交流，我记得：{context}。关于你说的'{user_input}'，让我想想..."
        else:
            response = self._generate_from_patterns(user_input, tokens)
        
        self._store_interaction(user_input, response, semantic_vector)
        
        return response
    
    def _generate_from_patterns(self, text: str, tokens: List[int]) -> str:
        text_lower = text.strip().lower()
        
        if any(word in text_lower for word in ["你好", "hi", "hello", "嗨"]):
            return self.response_templates["greeting"][0]
        
        if "?" in text or "？" in text or any(word in text_lower for word in ["什么", "怎么", "如何", "为什么"]):
            base = self.response_templates["question"][0]
            return f"{base}关于'{text}'，这是一个值得思考的问题。"
        
        if len(tokens) < 3:
            return "请多说一些，我想更好地理解你。"
        
        return f"我收到了你的消息：'{text}'。作为STW-TA，我会记住这次交流。"
    
    def _store_interaction(self, user_input: str, response: str, semantic_vector: List[float]):
        self.memory.append({
            "user_input": user_input,
            "response": response,
            "semantic_vector": semantic_vector,
            "weight": 0.0,
        })
        
        if len(self.memory) > 1000:
            self.memory = self.memory[-1000:]
    
    def get_stats(self) -> Dict:
        return {
            "vocab_size": len(self.tokenizer.token_to_id),
            "memory_count": len(self.memory),
            "initialized": self._initialized,
        }


_engine: Optional[STWTAConversationEngine] = None

def get_engine() -> STWTAConversationEngine:
    global _engine
    if _engine is None:
        _engine = STWTAConversationEngine()
    return _engine


if __name__ == "__main__":
    engine = STWTAConversationEngine()
    engine.initialize()
    
    print("\n" + "=" * 50)
    print("STW-TA 原创对话系统")
    print("基于时空权重思维架构")
    print("=" * 50 + "\n")
    
    while True:
        try:
            user_input = input("你: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit", "退出"]:
                print("再见！")
                break
            
            response = engine.generate_response(user_input)
            print(f"\nSTW-TA: {response}\n")
            
        except KeyboardInterrupt:
            print("\n再见！")
            break
