import os, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model, PeftModel
from trl import SFTTrainer

MODEL_NAME   = os.getenv("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
DATASET_PATH = os.getenv("DATASET_PATH", "/data/train.jsonl")
OUTPUT_DIR   = os.getenv("OUTPUT_DIR", "/outputs")
MAX_SEQ_LEN  = int(os.getenv("MAX_SEQ_LEN", "2048"))
BATCH_SIZE   = int(os.getenv("BATCH_SIZE", "1"))
GRAD_ACC     = int(os.getenv("GRAD_ACC", "4"))
LR           = float(os.getenv("LEARNING_RATE", "2e-4"))
NUM_EPOCHS   = int(os.getenv("NUM_EPOCHS", "3"))
MERGED_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "merged")

print("Merging LoRA adapter into base weights ...", flush=True)
base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
peft_model = PeftModel.from_pretrained(base_model, OUTPUT_DIR, device_map="cpu")
merged = peft_model.merge_and_unload()
merged.save_pretrained(MERGED_OUTPUT_DIR)
tokenizer.save_pretrained(MERGED_OUTPUT_DIR)
print(f"Merged model and tokenizer saved to {MERGED_OUTPUT_DIR}", flush=True)
