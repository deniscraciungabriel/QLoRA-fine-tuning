import os, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer, SFTConfig

MODEL_NAME   = os.getenv("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
DATASET_PATH = os.getenv("DATASET_PATH", "/data/train.jsonl")
OUTPUT_DIR   = os.getenv("OUTPUT_DIR", "/outputs")
MAX_SEQ_LEN  = int(os.getenv("MAX_SEQ_LEN", "2048"))
BATCH_SIZE   = int(os.getenv("BATCH_SIZE", "1"))
GRAD_ACC     = int(os.getenv("GRAD_ACC", "4"))
LR           = float(os.getenv("LEARNING_RATE", "2e-4"))
NUM_EPOCHS   = int(os.getenv("NUM_EPOCHS", "3"))

# Detect format from file extension: .txt → raw text (packing), anything else → JSON chat
IS_TEXT = DATASET_PATH.endswith(".txt")

os.makedirs(OUTPUT_DIR, exist_ok=True)

local_rank = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(local_rank)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

print(f"Loading base model: {MODEL_NAME}", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    dtype=torch.bfloat16,
    device_map={"": local_rank},
    attn_implementation="flash_attention_2",
)
model = prepare_model_for_kbit_training(model)
model.config.use_cache = False

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "v_proj"],
)

model = get_peft_model(model, lora_config)

print(f"Loading dataset from {DATASET_PATH} (mode: {'text' if IS_TEXT else 'json'})", flush=True)

if IS_TEXT:
    dataset = load_dataset("text", data_files=DATASET_PATH, split="train")
else:
    dataset = load_dataset("json", data_files=DATASET_PATH, split="train")

    def formatting_prompts_func(batch):
        return tokenizer.apply_chat_template(
            batch["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACC,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    logging_steps=10,
    save_steps=500,
    save_total_limit=2,
    bf16=True,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
    report_to="none",
    max_length=MAX_SEQ_LEN,
    packing=IS_TEXT,
    dataset_text_field="text" if IS_TEXT else None,
    deepspeed="ds_config.json",
)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    formatting_func=None if IS_TEXT else formatting_prompts_func,
    args=training_args,
)

print("Starting training ...", flush=True)
trainer.train()
trainer.save_model(OUTPUT_DIR)
