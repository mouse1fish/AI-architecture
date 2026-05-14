import sys
import os
import json
import traceback

MODEL_PATH = r"F:\trae--aidamoxing\大语言模型"
READY_FILE = r"F:\trae--aidamoxing\temp\llm_ready.json"
ERROR_FILE = r"F:\trae--aidamoxing\temp\llm_error.txt"

def main():
    try:
        import torch
        print(f"[LLM-Loader] PyTorch {torch.__version__}", flush=True)
        print(f"[LLM-Loader] CUDA: {torch.cuda.is_available()}", flush=True)

        if torch.cuda.is_available():
            free = torch.cuda.mem_get_info()[0] / 1024**3
            total = torch.cuda.mem_get_info()[1] / 1024**3
            print(f"[LLM-Loader] GPU VRAM: {free:.1f}GB free / {total:.1f}GB total", flush=True)

        from transformers import Qwen3_5ForConditionalGeneration, AutoTokenizer
        print("[LLM-Loader] Transformers imported", flush=True)

        print("[LLM-Loader] Loading tokenizer...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        print("[LLM-Loader] Tokenizer loaded!", flush=True)

        has_cuda = torch.cuda.is_available()
        dtype = torch.bfloat16 if has_cuda else torch.float16

        print(f"[LLM-Loader] Loading model (low_cpu_mem_usage, device_map=auto, dtype={dtype})...", flush=True)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            device_map="auto",
        )
        model.eval()
        dev = next(model.parameters()).device
        print(f"[LLM-Loader] Model loaded on {dev}!", flush=True)

        with open(READY_FILE, "w") as f:
            json.dump({"status": "ready", "device": str(dev)}, f)
        print("[LLM-Loader] Ready signal written!", flush=True)

    except Exception as e:
        print(f"[LLM-Loader] ERROR: {e}", flush=True)
        traceback.print_exc()
        try:
            with open(ERROR_FILE, "w") as f:
                f.write(str(e))
        except:
            pass
        sys.exit(1)

if __name__ == "__main__":
    main()
