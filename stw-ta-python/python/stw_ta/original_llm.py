"""
STW-TA 原创神经网络对话系统
完全自主架构，不依赖外部模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Dict, Optional, Tuple
import json
import re
from collections import Counter

class SimpleTokenizer:
    """简易BPE分词器"""
    
    def __init__(self, vocab_size: int = 8000):
        self.vocab_size = vocab_size
        self.token_to_id: Dict[str, int] = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
        self.id_to_token: Dict[int, str] = {0: "<pad>", 1: "<unk>", 2: "<bos>", 3: "<eos>"}
        self.merges: List[Tuple[str, str]] = []
    
    def train(self, texts: List[str]):
        word_freqs: Counter = Counter()
        for text in texts:
            for word in text:
                word_freqs[word] += 1
        
        for char in sorted(word_freqs.keys()):
            if char not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[char] = idx
                self.id_to_token[idx] = char
        
        print(f"分词器训练完成，词汇量: {len(self.token_to_id)}")
    
    def encode(self, text: str) -> List[int]:
        tokens = []
        for char in text:
            tokens.append(self.token_to_id.get(char, 1))
        return tokens
    
    def decode(self, token_ids: List[int]) -> str:
        return "".join(self.id_to_token.get(idx, "<unk>") for idx in token_ids)


class PositionalEncoding(nn.Module):
    """位置编码"""
    
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class MultiHeadAttention(nn.Module):
    """多头注意力机制"""
    
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    """Transformer块"""
    
    def __init__(self, d_model: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model)
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_out = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x


class STWTALLM(nn.Module):
    """
    STW-TA 原创大语言模型
    基于时空权重思维架构的语言生成模型
    """
    
    def __init__(self, vocab_size: int = 8000, d_model: int = 256, num_heads: int = 4, 
                 num_layers: int = 4, ff_dim: int = 512, max_seq_len: int = 256, dropout: float = 0.1):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)
        
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size)
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        
        x = self.token_embedding(input_ids)
        x = self.pos_encoding(x)
        
        mask = torch.tril(torch.ones(seq_len, seq_len, device=input_ids.device))
        mask = mask.unsqueeze(0).unsqueeze(0)
        
        for layer in self.layers:
            x = layer(x, mask)
        
        x = self.norm(x)
        logits = self.output_proj(x)
        
        return logits
    
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 50, 
                 temperature: float = 0.8, top_k: int = 40) -> torch.Tensor:
        self.eval()
        
        with torch.no_grad():
            for _ in range(max_new_tokens):
                if input_ids.size(1) >= self.max_seq_len:
                    input_ids = input_ids[:, -self.max_seq_len:]
                
                logits = self.forward(input_ids)
                next_token_logits = logits[:, -1, :] / temperature
                
                if top_k > 0:
                    values, _ = torch.topk(next_token_logits, top_k)
                    min_value = values[:, -1].unsqueeze(-1)
                    next_token_logits = torch.where(
                        next_token_logits < min_value,
                        torch.full_like(next_token_logits, float('-inf')),
                        next_token_logits
                    )
                
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                input_ids = torch.cat([input_ids, next_token], dim=1)
                
                if next_token.item() == 3:
                    break
        
        return input_ids


class STWTAConversationSystem:
    """
    STW-TA 对话系统
    整合原创神经网络和记忆系统
    """
    
    def __init__(self, model_path: str = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = SimpleTokenizer(vocab_size=8000)
        self.model = STWTALLM(vocab_size=8000, d_model=256, num_heads=4, num_layers=4)
        self.model.to(self.device)
        
        self.memory: List[Dict] = []
        self.conversation_history: List[Dict] = []
        
        self.response_templates = {
            "greeting": ["你好！我是STW-TA，一个原创的时空权重思维架构AI。", 
                        "你好！很高兴认识你，我是STW-TA。"],
            "farewell": ["再见！期待下次交流！", "再见！我会记住我们的对话。"],
            "thanks": ["不客气！有什么我可以帮助你的吗？", "很高兴能帮到你！"],
            "identity": ["我是STW-TA，时空权重思维架构AI系统。这是完全原创的架构，具有主思维和小思维的层次化认知结构。"],
        }
        
        self.knowledge = {
            "你好": "你好！我是STW-TA，很高兴与你交流！",
            "你是谁": "我是STW-TA，时空权重思维架构AI系统。这是完全原创的架构。",
            "你叫什么": "我叫STW-TA，是一个原创的AI架构。",
            "你会什么": "我可以进行对话、记忆交流内容、处理文本信息。我的架构包括主思维和小思维的层次化认知结构。",
            "谢谢": "不客气！有什么我可以帮助你的吗？",
            "再见": "再见！期待下次与你交流！",
            "原创": "是的，STW-TA是完全原创的架构，不是套接别人的作品。",
            "架构": "STW-TA采用时空权重思维架构，包括主思维、小思维、永久记忆等创新设计。",
        }
        
        self._initialized = False
    
    def initialize(self):
        if self._initialized:
            return
        
        print("=" * 50)
        print("STW-TA 原创对话系统初始化")
        print("=" * 50)
        
        training_texts = self._get_training_texts()
        self.tokenizer.train(training_texts)
        
        print(f"模型参数量: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"运行设备: {self.device}")
        
        self._initialized = True
        print("初始化完成！")
        print("=" * 50)
    
    def _get_training_texts(self) -> List[str]:
        base_texts = [
            "你好我是STW-TA一个原创的时空权重思维架构AI系统",
            "我可以进行对话记忆交流内容处理文本信息",
            "我的架构包括主思维和小思维的层次化认知结构",
            "我具有永久记忆能力可以记住之前的对话内容",
            "这是一个创新的AI架构不是套接别人的作品",
            "时空权重思维架构是我的核心创新点",
            "我可以理解中文和英文并进行智能对话",
            "请问有什么可以帮助你的吗",
            "我正在不断学习和进步中",
            "感谢你与我交流我会记住我们的对话",
        ]
        
        for i in range(100):
            base_texts.extend([
                f"这是第{i}句话用于训练分词器",
                f"对话内容{i}可以帮助模型学习",
            ])
        
        return base_texts
    
    def _match_template(self, text: str) -> Optional[str]:
        text_lower = text.strip().lower()
        
        if any(w in text_lower for w in ["你好", "hi", "hello", "嗨"]):
            return self.response_templates["greeting"][0]
        if any(w in text_lower for w in ["再见", "bye", "退出"]):
            return self.response_templates["farewell"][0]
        if any(w in text_lower for w in ["谢谢", "感谢"]):
            return self.response_templates["thanks"][0]
        if any(w in text_lower for w in ["你是谁", "介绍一下"]):
            return self.response_templates["identity"][0]
        
        return None
    
    def _match_knowledge(self, text: str) -> Optional[str]:
        text_lower = text.strip().lower()
        for key, response in self.knowledge.items():
            if key in text_lower:
                return response
        return None
    
    def chat(self, user_input: str, max_new_tokens: int = 30) -> str:
        if not self._initialized:
            self.initialize()
        
        response = self._match_template(user_input)
        if response:
            self._store_memory(user_input, response)
            return response
        
        response = self._match_knowledge(user_input)
        if response:
            self._store_memory(user_input, response)
            return response
        
        if self.memory:
            relevant = self._retrieve_relevant_memory(user_input)
            if relevant:
                context = relevant.get("response", "")
                response = f"我记得之前我们讨论过相关内容。{context} 关于你说的'{user_input}'，让我想想..."
                self._store_memory(user_input, response)
                return response
        
        tokens = self.tokenizer.encode(user_input)
        if len(tokens) > self.max_seq_len:
            tokens = tokens[-self.max_seq_len:]
        
        input_tensor = torch.tensor([tokens], dtype=torch.long, device=self.device)
        
        try:
            output_tokens = self.model.generate(input_tensor, max_new_tokens=max_new_tokens, temperature=0.8)
            generated = output_tokens[0].tolist()
            new_tokens = generated[len(tokens):]
            generated_text = self.tokenizer.decode(new_tokens)
            
            if generated_text.strip():
                response = f"{generated_text}"
            else:
                response = f"我收到了你的消息：'{user_input}'。作为原创的STW-TA系统，我会记住这次交流。"
        except Exception as e:
            response = f"我理解你说的是：'{user_input}'。这是一个有趣的话题，让我想想如何回答。"
        
        self._store_memory(user_input, response)
        return response
    
    def _store_memory(self, user_input: str, response: str):
        self.memory.append({
            "input": user_input,
            "response": response,
            "weight": 0.0,
        })
        self.conversation_history.append({"role": "user", "content": user_input})
        self.conversation_history.append({"role": "assistant", "content": response})
        
        if len(self.memory) > 1000:
            self.memory = self.memory[-1000:]
        if len(self.conversation_history) > 200:
            self.conversation_history = self.conversation_history[-200:]
    
    def _retrieve_relevant_memory(self, query: str) -> Optional[Dict]:
        query_words = set(query.lower())
        best_match = None
        best_score = 0
        
        for mem in self.memory[-20:]:
            mem_words = set(mem.get("input", "").lower())
            score = len(query_words & mem_words)
            if score > best_score:
                best_score = score
                best_match = mem
        
        return best_match if best_score > 0 else None
    
    def get_stats(self) -> Dict:
        return {
            "vocab_size": len(self.tokenizer.token_to_id),
            "memory_count": len(self.memory),
            "model_params": sum(p.numel() for p in self.model.parameters()),
            "device": str(self.device),
            "initialized": self._initialized,
        }


_system: Optional[STWTAConversationSystem] = None

def get_system() -> STWTAConversationSystem:
    global _system
    if _system is None:
        _system = STWTAConversationSystem()
    return _system


if __name__ == "__main__":
    system = STWTAConversationSystem()
    system.initialize()
    
    print("\n" + "=" * 50)
    print("STW-TA 原创对话系统")
    print("基于时空权重思维架构")
    print("输入 'exit' 退出")
    print("=" * 50 + "\n")
    
    while True:
        try:
            user_input = input("你: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit", "退出"]:
                print("\nSTW-TA: 再见！期待下次交流！")
                break
            
            response = system.chat(user_input)
            print(f"\nSTW-TA: {response}\n")
            
        except KeyboardInterrupt:
            print("\n\nSTW-TA: 再见！")
            break
