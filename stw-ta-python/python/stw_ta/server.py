"""
STW-TA Web Server
原创对话系统Web服务
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional
import uvicorn

from stw_ta.original_llm import get_system

app = FastAPI(title="STW-TA Original API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

conversation_history = []

class ChatRequest(BaseModel):
    message: str
    max_tokens: Optional[int] = 30

class ChatResponse(BaseModel):
    response: str
    history_length: int

@app.on_event("startup")
async def startup():
    system = get_system()
    system.initialize()

@app.get("/")
async def index():
    return HTMLResponse(content=get_html())

@app.get("/api/stats")
async def stats():
    system = get_system()
    return system.get_stats()

@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    global conversation_history
    system = get_system()
    
    response = system.chat(req.message, req.max_tokens)
    
    conversation_history.append({"role": "user", "content": req.message})
    conversation_history.append({"role": "assistant", "content": response})
    
    if len(conversation_history) > 100:
        conversation_history = conversation_history[-100:]
    
    return ChatResponse(response=response, history_length=len(conversation_history))

@app.post("/api/clear")
async def clear():
    global conversation_history
    conversation_history = []
    return {"status": "cleared"}

def get_html() -> str:
    return """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>STW-TA 原创对话系统</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 100%);
            color: #eee;
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
        }
        .container {
            width: 100%;
            max-width: 800px;
            height: 90vh;
            display: flex;
            flex-direction: column;
            padding: 20px;
        }
        header {
            text-align: center;
            padding: 20px 0;
            border-bottom: 1px solid rgba(255,255,255,0.1);
            margin-bottom: 20px;
        }
        h1 {
            font-size: 2.2em;
            background: linear-gradient(90deg, #00ff88, #00d4ff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .badge {
            display: inline-block;
            padding: 4px 12px;
            background: rgba(0,255,136,0.2);
            border: 1px solid rgba(0,255,136,0.4);
            border-radius: 12px;
            font-size: 0.8em;
            margin-top: 8px;
            color: #00ff88;
        }
        .chat-container {
            flex: 1;
            display: flex;
            flex-direction: column;
            background: rgba(255,255,255,0.03);
            border-radius: 16px;
            border: 1px solid rgba(255,255,255,0.08);
            overflow: hidden;
        }
        .messages {
            flex: 1;
            overflow-y: auto;
            padding: 20px;
        }
        .message {
            padding: 12px 16px;
            margin: 10px 0;
            border-radius: 12px;
            max-width: 80%;
            line-height: 1.6;
            white-space: pre-wrap;
        }
        .message.user {
            background: linear-gradient(135deg, #00ff88, #00cc6a);
            color: #000;
            margin-left: auto;
        }
        .message.ai {
            background: rgba(0,212,255,0.1);
            border: 1px solid rgba(0,212,255,0.2);
        }
        .input-area {
            padding: 20px;
            background: rgba(0,0,0,0.3);
            display: flex;
            gap: 10px;
        }
        input {
            flex: 1;
            padding: 14px 18px;
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 25px;
            background: rgba(255,255,255,0.05);
            color: #fff;
            font-size: 1em;
            outline: none;
        }
        input:focus { 
            border-color: #00ff88;
            background: rgba(255,255,255,0.08);
        }
        button {
            padding: 14px 28px;
            border: none;
            border-radius: 25px;
            cursor: pointer;
            font-size: 1em;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        .btn-send {
            background: linear-gradient(135deg, #00ff88, #00cc6a);
            color: #000;
        }
        .btn-send:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(0,255,136,0.3);
        }
        .btn-clear {
            background: rgba(255,100,100,0.15);
            color: #ff6b6b;
            border: 1px solid rgba(255,100,100,0.3);
        }
        .status {
            text-align: center;
            padding: 8px;
            color: #666;
            font-size: 0.85em;
        }
        .loading {
            display: inline-block;
            width: 16px;
            height: 16px;
            border: 2px solid rgba(255,255,255,0.2);
            border-radius: 50%;
            border-top-color: #00ff88;
            animation: spin 1s linear infinite;
        }
        @keyframes spin { to { transform: rotate(360deg); } }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>STW-TA</h1>
            <div class="badge">原创架构 · 不依赖外部模型</div>
        </header>
        <div class="chat-container">
            <div class="messages" id="messages">
                <div class="message ai">你好！我是STW-TA，一个完全原创的时空权重思维架构AI系统。

我的特点：
• 原创神经网络架构
• 永久记忆能力
• 主思维+小思维层次化认知
• 不依赖任何外部模型

让我们开始对话吧！</div>
            </div>
            <div class="status" id="status">原创模型已就绪</div>
            <div class="input-area">
                <input type="text" id="input" placeholder="输入消息..." onkeypress="if(event.key==='Enter')send()">
                <button class="btn-send" onclick="send()">发送</button>
                <button class="btn-clear" onclick="clearChat()">清空</button>
            </div>
        </div>
    </div>
    <script>
        const messagesEl = document.getElementById('messages');
        const inputEl = document.getElementById('input');
        const statusEl = document.getElementById('status');
        
        function addMessage(text, isUser) {
            const div = document.createElement('div');
            div.className = 'message ' + (isUser ? 'user' : 'ai');
            div.textContent = text;
            messagesEl.appendChild(div);
            messagesEl.scrollTop = messagesEl.scrollHeight;
        }
        
        function setLoading(loading) {
            statusEl.innerHTML = loading 
                ? '<span class="loading"></span> 思考中...' 
                : '原创模型已就绪';
        }
        
        async function send() {
            const text = inputEl.value.trim();
            if (!text) return;
            
            addMessage(text, true);
            inputEl.value = '';
            setLoading(true);
            
            try {
                const res = await fetch('/api/chat', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({message: text})
                });
                const data = await res.json();
                addMessage(data.response, false);
            } catch (e) {
                addMessage('连接错误: ' + e.message, false);
            }
            
            setLoading(false);
            inputEl.focus();
        }
        
        async function clearChat() {
            await fetch('/api/clear', {method: 'POST'});
            messagesEl.innerHTML = '<div class="message ai">对话已清空，重新开始吧！</div>';
        }
        
        inputEl.focus();
    </script>
</body>
</html>
"""

if __name__ == "__main__":
    print("=" * 50)
    print("STW-TA 原创对话系统 Web服务")
    print("=" * 50)
    print()
    print("打开浏览器访问: http://localhost:8000")
    print()
    uvicorn.run(app, host="0.0.0.0", port=8000)
