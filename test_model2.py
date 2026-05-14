import sys
import os

print("START", flush=True)
print(f"Python: {sys.version}", flush=True)
print(f"PID: {os.getpid()}", flush=True)

try:
    import torch
    print(f"PyTorch: {torch.__version__}", flush=True)
    print(f"CUDA: {torch.cuda.is_available()}", flush=True)
except Exception as e:
    print(f"PyTorch import error: {e}", flush=True)

try:
    from transformers import AutoTokenizer
    print("AutoTokenizer imported", flush=True)
except Exception as e:
    print(f"Transformers import error: {e}", flush=True)

try:
    print("Loading tokenizer...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(r"F:\trae--aidamoxing\大语言模型", trust_remote_code=True)
    print("Tokenizer loaded!", flush=True)
except Exception as e:
    print(f"Tokenizer error: {e}", flush=True)
    import traceback
    traceback.print_exc()

try:
    from transformers import Qwen3_5ForConditionalGeneration
    print("Model class imported", flush=True)
    print("Loading model...", flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        r"F:\trae--aidamoxing\大语言模型",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    print("Model loaded!", flush=True)
    model.eval()
    print("Model eval done!", flush=True)
except Exception as e:
    print(f"Model error: {e}", flush=True)
    import traceback
    traceback.print_exc()

print("ALL DONE", flush=True)
