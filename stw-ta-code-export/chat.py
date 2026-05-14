import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Dict
from collections import Counter

class Tokenizer:
    def __init__(self):
        self.t2i: Dict[str, int] = {"<pad>": 0, "<unk>": 1}
        self.i2t: Dict[int, str] = {0: "<pad>", 1: "<unk>"}
    
    def train(self, texts: List[str]):
        c = Counter()
        for t in texts:
            c.update(t)
        for ch in sorted(c):
            if ch not in self.t2i:
                self.t2i[ch] = len(self.t2i)
                self.i2t[len(self.i2t)] = ch
        print(f"Vocab: {len(self.t2i)}")
    
    def enc(self, s: str) -> List[int]:
        return [self.t2i.get(x, 1) for x in s]
    
    def dec(self, ids: List[int]) -> str:
        return "".join(self.i2t.get(i, "?") for i in ids)

class PE(nn.Module):
    def __init__(self, d, L=512):
        super().__init__()
        pe = torch.zeros(L, d)
        p = torch.arange(0, L).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(p * div)
        pe[:, 1::2] = torch.cos(p * div)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class MHA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.hd = h, d // h
        self.q, self.k, self.v, self.o = nn.Linear(d,d), nn.Linear(d,d), nn.Linear(d,d), nn.Linear(d,d)
    def forward(self, x, m=None):
        B, L, D = x.shape
        q = self.q(x).view(B, L, self.h, self.hd).transpose(1, 2)
        k = self.k(x).view(B, L, self.h, self.hd).transpose(1, 2)
        v = self.v(x).view(B, L, self.h, self.hd).transpose(1, 2)
        s = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hd)
        if m is not None: s = s.masked_fill(m == 0, float('-inf'))
        a = F.softmax(s, dim=-1)
        return self.o(torch.matmul(a, v).transpose(1, 2).contiguous().view(B, L, D))

class Block(nn.Module):
    def __init__(self, d, h, f):
        super().__init__()
        self.a = MHA(d, h)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, f), nn.GELU(), nn.Linear(f, d))
    def forward(self, x, m=None):
        return self.n2(self.n1(x + self.a(x, m)) + self.ff(self.n1(x + self.a(x, m))))

class LLM(nn.Module):
    def __init__(self, V=8000, d=256, h=4, l=4, f=512, M=256):
        super().__init__()
        self.M = M
        self.e = nn.Embedding(V, d)
        self.p = PE(d, M)
        self.ls = nn.ModuleList([Block(d, h, f) for _ in range(l)])
        self.n = nn.LayerNorm(d)
        self.h = nn.Linear(d, V)
    def forward(self, i):
        L = i.size(1)
        x = self.p(self.e(i))
        m = torch.tril(torch.ones(L, L, device=i.device)).unsqueeze(0).unsqueeze(0)
        for l in self.ls: x = l(x, m)
        return self.h(self.n(x))
    def gen(self, i, n=50, t=0.8, k=40):
        self.eval()
        with torch.no_grad():
            for _ in range(n):
                if i.size(1) >= self.M: i = i[:, -self.M:]
                l = self.forward(i)[:, -1, :] / t
                if k > 0:
                    v, _ = torch.topk(l, k)
                    l = torch.where(l < v[:, -1:], float('-inf'), l)
                i = torch.cat([i, torch.multinomial(F.softmax(l, dim=-1), 1)], dim=1)
        return i

class Chat:
    def __init__(self):
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = Tokenizer()
        self.m = LLM().to(self.dev)
        self.kb = {"hello": "Hi! I'm STW-TA!", "who": "I'm STW-TA, original AI.", "bye": "Bye!"}
        self.ok = False
    def init(self):
        if self.ok: return
        print("STW-TA Ready")
        self.tok.train(["Hello STW TA"] + [f"x{i}" for i in range(50)])
        print(f"Params: {sum(p.numel() for p in self.m.parameters()):,}")
        self.ok = True
    def chat(self, s):
        if not self.ok: self.init()
        for k, v in self.kb.items():
            if k in s.lower(): return v
        return f"Got: {s}"

if __name__ == "__main__":
    c = Chat()
    c.init()
    print("Type 'exit' to quit")
    while True:
        try:
            m = input("You: ").strip()
            if not m: continue
            if m.lower() in ["exit", "quit"]: break
            print(f"STW-TA: {c.chat(m)}")
        except: break
