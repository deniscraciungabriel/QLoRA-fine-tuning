import os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_NAME   = os.getenv("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
OUTPUT_DIR   = os.getenv("OUTPUT_DIR", "/outputs")
MERGED_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "merged")

print("Merging LoRA adapter into base weights ...", flush=True)
base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
peft_model = PeftModel.from_pretrained(base_model, OUTPUT_DIR, device_map="cpu")
merged = peft_model.merge_and_unload()
merged.save_pretrained(MERGED_OUTPUT_DIR)
tokenizer.save_pretrained(MERGED_OUTPUT_DIR)
print(f"Merged model and tokenizer saved to {MERGED_OUTPUT_DIR}", flush=True)
