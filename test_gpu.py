import sys
import os
import traceback

print("START", flush=True)

try:
    import torch
    print(f"PyTorch: {torch.__version__}", flush=True)
    print(f"CUDA: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        free_mem = torch.cuda.mem_get_info()[0] / 1024**3
        total_mem = torch.cuda.mem_get_info()[1] / 1024**3
        print(f"GPU VRAM: {free_mem:.1f}GB free / {total_mem:.1f}GB total", flush=True)

    import psutil
    m = psutil.virtual_memory()
    print(f"CPU RAM: {m.available/1024**3:.1f}GB available / {m.total/1024**3:.1f}GB total", flush=True)

    from transformers import Qwen3_5ForConditionalGeneration, AutoTokenizer
    print("Transformers imported", flush=True)

    print("Loading tokenizer...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(r"F:\trae--aidamoxing\大语言模型", trust_remote_code=True)
    print("Tokenizer loaded!", flush=True)

    print("Loading model with low_cpu_mem_usage=True + device_map=auto...", flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        r"F:\trae--aidamoxing\大语言模型",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"Model loaded!", flush=True)
    if hasattr(model, 'hf_device_map'):
        print(f"Device map: {model.hf_device_map}", flush=True)

    if torch.cuda.is_available():
        print(f"GPU VRAM after load: {torch.cuda.mem_get_info()[0] / 1024**3:.1f}GB free", flush=True)

    prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) if hasattr(v, 'to') else v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    print(f"Input shape: {inputs['input_ids'].shape}", flush=True)

    print("Generating...", flush=True)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    result = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"Result: {result}", flush=True)
    print("SUCCESS!", flush=True)

except Exception as e:
    print(f"ERROR: {e}", flush=True)
    traceback.print_exc()
