import sys
import traceback

try:
    import torch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    from transformers import Qwen3_5ForConditionalGeneration, AutoTokenizer
    print("Transformers imported successfully")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(r"F:\trae--aidamoxing\大语言模型", trust_remote_code=True)
    print("Tokenizer loaded!")

    print("Loading model on CPU (bfloat16)...")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        r"F:\trae--aidamoxing\大语言模型",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.eval()
    print("Model loaded on CPU!")

    prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    print(f"Input IDs shape: {inputs['input_ids'].shape}")

    print("Generating...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    result = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"Result: {result}")
    print("DONE!")

except Exception as e:
    print(f"ERROR: {e}")
    traceback.print_exc()
