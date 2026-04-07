# Code Walkthrough: What Every Line Does

This is the **practical** companion to [THEORY.md](THEORY.md). It walks through every file in the project, explains what each block of code does, what libraries are being used, and why things are written the way they are. If you've never written training code before, start here.

---

## Table of Contents

1. [Libraries used](#libraries-used)
2. [Infrastructure: Dockerfile, docker-compose, shell scripts](#infrastructure)
3. [dataset_conversion.py — CSV to JSONL](#dataset_conversionpy)
4. [generate_qa.py — plain text to Q&A training data](#generate_qapy)
5. [train.py — the training script](#trainpy)
6. [ds_config.json — DeepSpeed configuration](#ds_configjson)
7. [merge.py — merging LoRA into the base model](#mergepy)
8. [inference.py — chatting with the model](#inferencepy)
9. [run_gguf_conversion.sh — GGUF conversion](#run_gguf_conversionsh)
10. [create_ollama.sh and Modelfile — Ollama deployment](#create_ollamash-and-modelfile)

---

## Libraries Used

These are installed via `requirements.txt` inside the Docker container.

| Library | Version | What it does in this project |
|---------|---------|------------------------------|
| `transformers` | 4.57.1 | Hugging Face's model loading library. Provides `AutoModelForCausalLM` and `AutoTokenizer` — the main classes for loading any LLM and its tokenizer from Hugging Face Hub. |
| `peft` | 0.17.1 | Parameter-Efficient Fine-Tuning. Provides `LoraConfig` (LoRA settings), `get_peft_model` (wraps a model with LoRA adapters), `prepare_model_for_kbit_training` (prepares a quantized model for training), and `PeftModel` (loads a base model + saved adapters). |
| `trl` | 0.24.0 | Transformer Reinforcement Learning library. We use `SFTTrainer` (Supervised Fine-Tuning Trainer) and `SFTConfig` — a training loop purpose-built for fine-tuning LLMs on chat/instruction data. |
| `bitsandbytes` | 0.48.2 | CUDA-accelerated quantization. Provides the 4-bit NF4 quantization used to compress the model, and the `paged_adamw_8bit` optimizer. |
| `accelerate` | 1.11.0 | Hugging Face's distributed training library. Works behind the scenes to coordinate training across multiple GPUs. Integrates with DeepSpeed. |
| `deepspeed` | 0.18.1 | Microsoft's distributed training engine. Provides ZeRO (Zero Redundancy Optimizer) to partition optimizer state and gradients across GPUs, reducing per-GPU memory. |
| `datasets` | 4.3.0 | Hugging Face's dataset loading library. Provides `load_dataset` which reads JSONL, text, CSV, and many other formats into a standardized Dataset object. |
| `flash-attn` | 2.7.4.post1 | Flash Attention 2 — a fast and memory-efficient attention implementation. Required for packing (concatenating multiple samples into one sequence) to work correctly, because it respects sample boundaries. |
| `sentencepiece` | 0.2.1 | Tokenizer backend used by some models (e.g., Llama). Needed at runtime even if you don't call it directly. |
| `einops` | 0.8.1 | Tensor operation library used internally by some model architectures. |
| `evaluate` | 0.4.6 | Hugging Face's metrics library. Available for evaluation, not directly used in the training script. |
| `protobuf` | 6.33.0 | Serialization library required by `sentencepiece` and some model configs. |

---

## Infrastructure

### Dockerfile

```dockerfile
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel
```

The base image is an official PyTorch image with CUDA 12.1 and cuDNN 9 pre-installed. The `-devel` variant includes CUDA compiler tools (`nvcc`), which are needed to build `flash-attn` and `bitsandbytes` from source.

```dockerfile
ENV CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH \
```

Points the build system to the CUDA installation so that C extensions (like flash-attn) can find the CUDA compiler and libraries.

```dockerfile
    HF_HOME=/hf_cache \
```

Tells the Hugging Face libraries to store downloaded models in `/hf_cache` instead of the default `~/.cache/huggingface`. This directory is mounted as a volume, so downloads persist between container runs.

```dockerfile
    TOKENIZERS_PARALLELISM=false \
```

Disables parallel tokenizer processing. Without this, you get a warning about forking with parallelism enabled, which can deadlock in multi-GPU setups.

```dockerfile
    OMP_NUM_THREADS=1 \
```

Limits OpenMP (CPU parallelism) to 1 thread per process. In multi-GPU training, each GPU runs its own process — you don't want them fighting over CPU threads.

```dockerfile
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
```

Tells PyTorch's CUDA memory allocator to use expandable memory segments instead of fixed ones. Reduces memory fragmentation during training. (Note: some older CUDA versions don't support this and will print a warning — it's harmless.)

```dockerfile
    TORCH_CUDA_ARCH_LIST="8.6"
```

Tells PyTorch which GPU architecture to compile CUDA kernels for. `8.6` is the compute capability for NVIDIA RTX A4000. If you have a different GPU, change this. Common values:
- `7.5` — RTX 2080, T4
- `8.0` — A100
- `8.6` — RTX 3090, A4000
- `8.9` — RTX 4090, L40
- `9.0` — H100

```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential && \
    rm -rf /var/lib/apt/lists/*
```

Installs `git` (needed to clone repos and for some pip installs) and `build-essential` (C compiler, needed to build flash-attn from source).

```dockerfile
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt
```

Installs Python dependencies. `--no-cache-dir` avoids storing pip's download cache in the image, keeping the image smaller.

```dockerfile
ENV NUM_GPUS=2
```

Default GPU count, read by `run_training.sh` inside the container. Overridden by `.env.dev` when running via docker-compose.

---

### docker-compose.yaml

```yaml
services:
  qlora-trainer:
    build: .
    image: qlora-trainer:latest
    shm_size: "16g"
```

`shm_size: "16g"` sets the shared memory (`/dev/shm`) to 16 GB. PyTorch's DataLoader uses shared memory to pass data between worker processes. The Docker default (64 MB) is far too small and causes crashes during training.

```yaml
    env_file:
      - .env.dev
```

Loads all variables from `.env.dev` into the container's environment. This is how `train.py` receives `MODEL_NAME`, `DATASET_PATH`, `HF_TOKEN`, etc.

```yaml
    volumes:
      - ./app:/app
      - ./data:/data
      - ./outputs:/outputs
      - ./hf_cache:/hf_cache
      - ./llama.cpp:/llama.cpp
```

Mounts host directories into the container. This means:
- Code changes in `app/` are immediately visible inside the container (no rebuild needed)
- Training outputs in `outputs/` persist after the container exits
- Downloaded models in `hf_cache/` are cached across runs
- `llama.cpp` is available for GGUF conversion

```yaml
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: ${NUM_GPUS:-2}
              capabilities: [gpu]
```

Reserves NVIDIA GPUs for the container. `${NUM_GPUS:-2}` reads from `.env.dev`, defaulting to 2. The container only sees the reserved GPUs.

---

### run_training.sh

```bash
docker compose run qlora-trainer sh -c "torchrun --nproc_per_node=\$NUM_GPUS /app/train.py"
```

- `docker compose run` — starts a one-off container from the `qlora-trainer` service
- `sh -c "..."` — runs the command in a shell inside the container
- `torchrun` — PyTorch's distributed launcher. It starts `$NUM_GPUS` copies of `train.py`, each assigned a different GPU via the `LOCAL_RANK` environment variable
- `\$NUM_GPUS` — the backslash escapes the `$` so it's resolved inside the container (from `.env.dev`), not on the host

---

## dataset_conversion.py

```python
import csv, json, sys

in_csv = sys.argv[1]
out_jsonl = sys.argv[2]
```

Takes two command-line arguments: input CSV path and output JSONL path.

```python
with open(in_csv, newline='', encoding='utf-8') as f_in, open(out_jsonl, 'w', encoding='utf-8') as f_out:
    reader = csv.DictReader(f_in)
```

`csv.DictReader` reads each CSV row as a dictionary keyed by column headers. So `row['title']` gives the post title.

```python
    for row in reader:
        user_text = f"<tx> {row['title']} <sx> {row['submission_text']}"
        assistant_text = row['comment']
```

Formats the user input by combining the post title and body with `<tx>` and `<sx>` tags as separators. These tags are arbitrary markers — the model learns to associate them with structure during training.

```python
        messages = [
            {"role": "system", "content": "You are a helpful Reddit commenter for r/soccer discussions."},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ]
        f_out.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
```

Writes one JSON object per line. This is the standard chat format that `SFTTrainer` expects: a list of messages with `role` and `content` fields. `ensure_ascii=False` preserves Unicode characters (accented player names, etc.) instead of escaping them.

---

## generate_qa.py

This script bridges the gap between "I have a plain text file" and "I need chat-formatted training data." It takes a text file (a book, a document, etc.), splits it into chunks, sends each chunk to a local LLM running in Ollama, and asks it to generate question-answer pairs. The output is a JSONL file ready for fine-tuning.

**Entry point:** `run_generate_qa.sh`

### Why this exists

Fine-tuning on raw text teaches the model to *continue* text in that style, but it doesn't teach the model to *answer questions* about the content in a chat. For the model to use knowledge from a book during conversations, the training data needs to be in chat format (system/user/assistant). Manually writing thousands of Q&A pairs from a book isn't practical, so this script automates it using a local LLM.

### Imports

```python
import argparse, json, re, sys, time, urllib.request, urllib.error
```

No external dependencies — only Python standard library. The script communicates with Ollama over HTTP, so it doesn't need the `ollama` Python package. This means it works inside the Docker container without adding anything to `requirements.txt`.

### Defaults

```python
DEFAULT_MODEL = "qwen3:32b"
DEFAULT_HOST = "http://host.docker.internal:11434"
DEFAULT_PAIRS = 5
DEFAULT_CHUNK_SIZE = 1500  # characters (~375 tokens)
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
```

- `DEFAULT_MODEL` — which Ollama model generates the Q&A pairs. A larger model produces higher-quality pairs. `qwen3:32b` is a good balance of quality and speed
- `DEFAULT_HOST` — `host.docker.internal` is a special Docker DNS name that resolves to the host machine. Since Ollama runs on the host (not in the container), the script needs this to reach the Ollama API at port 11434
- `DEFAULT_PAIRS` — how many Q&A pairs to generate per text chunk. 5 is a reasonable default; more pairs per chunk means more training data but also more chance of repetitive or low-quality questions
- `DEFAULT_CHUNK_SIZE` — 1500 characters is roughly 375 tokens. This keeps each chunk small enough that the LLM can process it reliably while retaining enough context for meaningful questions
- `DEFAULT_SYSTEM_PROMPT` — the system prompt that gets embedded in every training example. This should match whatever you want the fine-tuned model's personality to be during inference

### Argument parsing

```python
def parse_args():
    p = argparse.ArgumentParser(description="Generate Q&A pairs from text using a local Ollama model.")
    p.add_argument("input", help="Path to the input text file")
    p.add_argument("output", help="Path to the output JSONL file")
    p.add_argument("--model", default=DEFAULT_MODEL, ...)
    p.add_argument("--host", default=DEFAULT_HOST, ...)
    p.add_argument("--pairs", type=int, default=DEFAULT_PAIRS, ...)
    p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, ...)
    p.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT, ...)
    return p.parse_args()
```

Uses `argparse` — Python's built-in command-line argument parser. Two positional arguments (input file, output file) and five optional flags. Everything has a default so the simplest usage is just `python generate_qa.py input.txt output.jsonl`.

### Chunking the text

```python
def chunk_text(text, chunk_size, overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size

        if end < len(text):
            break_point = text.rfind("\n\n", start + chunk_size // 2, end + overlap)
            if break_point != -1:
                end = break_point
            else:
                break_point = text.rfind("\n", start + chunk_size // 2, end + overlap)
                if break_point != -1:
                    end = break_point

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    return chunks
```

Splits the full text into pieces of roughly `chunk_size` characters. Instead of cutting blindly at character boundaries (which would split mid-sentence), it looks for natural break points:

1. First tries to break at a **double newline** (paragraph boundary) — the strongest natural break
2. Falls back to a **single newline** (line break)
3. If neither is found near the target length, cuts at the raw character position

The search window is `start + chunk_size // 2` to `end + overlap` — this means it looks for breaks in the second half of the chunk, allowing some flexibility (the `overlap` of 200 characters). This prevents chunks from being too short when a break is found early.

### Calling Ollama

```python
def call_ollama(host, model, prompt, retries=3):
    url = f"{host}/api/generate"
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.7,
            "num_predict": 2048,
        }
    }).encode("utf-8")
```

Calls Ollama's `/api/generate` endpoint — the non-streaming text generation API.

- `stream: False` — return the full response at once instead of token-by-token. Simpler to parse
- `temperature: 0.7` — moderate randomness for diverse but coherent questions
- `num_predict: 2048` — allow up to 2048 tokens in the response. 5 Q&A pairs in JSON typically need 500-1000 tokens, so this gives plenty of room

```python
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result.get("response", "")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries - 1:
                wait = 2 ** attempt
                print(f"  Retry {attempt + 1}/{retries} after error: {e}. Waiting {wait}s...", flush=True)
                time.sleep(wait)
            else:
                raise
```

Retries up to 3 times with exponential backoff (1s, 2s, 4s). LLM inference can time out or fail transiently — a 300-second timeout handles large chunks that take a while to process. Uses `urllib.request` (standard library) instead of `requests` to avoid adding a dependency.

### The generation prompt

```python
def build_prompt(chunk, num_pairs):
    return f"""Read the following text carefully, then generate exactly {num_pairs} question-answer pairs based on it.

Rules:
- Each question should be something a person might naturally ask about the content.
- Each answer should be detailed and self-contained (a reader shouldn't need the original text to understand it).
- Vary question types: factual, interpretive, explanatory.
- Do NOT reference "the text" or "the passage" in your answers. Answer as if you have the knowledge directly.
- Output ONLY valid JSON: a list of objects with "question" and "answer" keys. No other text, no markdown fences.

Text:
\"\"\"
{chunk}
\"\"\"

Output format (exactly this, no extra text):
[
  {{"question": "...", "answer": "..."}},
  {{"question": "...", "answer": "..."}}
]"""
```

The prompt is carefully structured to get usable output:

- **"self-contained"** — prevents answers like "as mentioned in the text," which would be meaningless without context during inference
- **"Do NOT reference the text"** — trains the model to answer as if it has the knowledge directly, not as a reading comprehension exercise
- **"Vary question types"** — produces factual ("what happened?"), interpretive ("why did X?"), and explanatory ("how does X work?") questions for richer training signal
- **"Output ONLY valid JSON"** — the output needs to be machine-parseable. The explicit format example guides the LLM
- `{{"question"}}` — double braces are Python f-string escapes, producing literal `{` in the output

### Parsing the LLM response

```python
def extract_json_array(text):
    text = text.strip()

    # Remove markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    # Remove <think>...</think> blocks (some models include reasoning)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.strip()
```

LLMs are unreliable at following output format instructions exactly. This function handles the common deviations:

- **Markdown fences** — many models wrap JSON in ` ```json ... ``` ` even when told not to
- **`<think>` blocks** — reasoning models (like DeepSeek-R1, Qwen3 with thinking) emit their chain-of-thought in `<think>` tags before the actual answer. `re.DOTALL` makes `.` match newlines so the entire block is removed

```python
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass

    return None
```

Two-stage parsing:
1. Try to parse the entire cleaned text as JSON directly
2. If that fails, search for anything that looks like a JSON array (`[...]`) anywhere in the text and try to parse just that

Returns `None` if neither works — the main loop logs it as a failed chunk and moves on.

### Main processing loop

```python
    with open(args.output, "w", encoding="utf-8") as f_out:
        for i, chunk in enumerate(chunks):
            prompt = build_prompt(chunk, args.pairs)
            response = call_ollama(args.host, args.model, prompt)
            pairs = extract_json_array(response)
```

For each chunk: build the prompt, call Ollama, parse the JSON response.

```python
            for pair in pairs:
                q = pair.get("question", "").strip()
                a = pair.get("answer", "").strip()
                if not q or not a:
                    continue

                entry = {
                    "messages": [
                        {"role": "system", "content": args.system_prompt},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": a},
                    ]
                }
                f_out.write(json.dumps(entry, ensure_ascii=False) + "\n")
```

Each Q&A pair is written as a JSONL line in the exact format that `train.py` expects — a `messages` array with system, user, and assistant roles. The system prompt from `--system-prompt` is embedded in every example so the model learns to associate that persona with the knowledge.

Empty questions or answers are silently skipped. `ensure_ascii=False` preserves non-ASCII characters.

### run_generate_qa.sh

```bash
docker compose run --rm qlora-trainer python /app/generate_qa.py "$@"
```

`"$@"` passes all command-line arguments through to the Python script. `--rm` removes the container after it exits. The script runs inside Docker so it has access to the `/data` volume mount, but reaches Ollama on the host via `host.docker.internal`.

---

## train.py

This is the core of the project. Let's go block by block.

### Imports

```python
import os, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer, SFTConfig
```

- `AutoModelForCausalLM` — loads any causal language model (GPT-style, left-to-right text generation) from Hugging Face by name
- `AutoTokenizer` — loads the matching tokenizer (converts text to/from token IDs)
- `BitsAndBytesConfig` — configuration object for 4-bit quantization
- `LoraConfig` — defines the LoRA adapter settings (rank, alpha, which layers to target)
- `prepare_model_for_kbit_training` — patches a quantized model so gradients can flow through it
- `get_peft_model` — wraps a model with LoRA adapters
- `SFTTrainer` — a training loop for supervised fine-tuning of LLMs
- `SFTConfig` — training hyperparameters (batch size, learning rate, etc.)

### Configuration from environment

```python
MODEL_NAME   = os.getenv("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
DATASET_PATH = os.getenv("DATASET_PATH", "/data/train.jsonl")
OUTPUT_DIR   = os.getenv("OUTPUT_DIR", "/outputs")
MAX_SEQ_LEN  = int(os.getenv("MAX_SEQ_LEN", "2048"))
BATCH_SIZE   = int(os.getenv("BATCH_SIZE", "1"))
GRAD_ACC     = int(os.getenv("GRAD_ACC", "4"))
LR           = float(os.getenv("LEARNING_RATE", "2e-4"))
NUM_EPOCHS   = int(os.getenv("NUM_EPOCHS", "3"))
```

All configurable via `.env.dev`. The second argument to `os.getenv` is the default if the variable isn't set.

### Format detection

```python
IS_TEXT = DATASET_PATH.endswith(".txt")
```

If the dataset file ends in `.txt`, the trainer treats it as raw text (e.g., a book). Otherwise it expects JSONL chat format. This flag controls several downstream choices (packing, formatting function, dataset field).

### Multi-GPU setup

```python
local_rank = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(local_rank)
```

`torchrun` sets `LOCAL_RANK` to 0 for the first GPU process, 1 for the second, etc. Each process sets its CUDA device to its assigned GPU. Without this, both processes would try to use GPU 0.

### 4-bit quantization config

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
```

- `load_in_4bit=True` — store model weights in 4 bits instead of 16/32
- `bnb_4bit_quant_type="nf4"` — Normal Float 4, a quantization scheme optimized for the bell-curve distribution of neural network weights. Better than naive 4-bit (FP4)
- `bnb_4bit_compute_dtype=torch.bfloat16` — when the model computes (matrix multiplications), temporarily dequantize to bfloat16. bfloat16 has the same range as float32 but lower precision, avoiding the overflow issues of float16
- `bnb_4bit_use_double_quant=True` — quantize the quantization constants themselves, saving an extra ~0.4 bits per parameter with negligible quality loss

### Model loading

```python
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    dtype=torch.bfloat16,
    device_map={"": local_rank},
    attn_implementation="flash_attention_2",
)
```

- `MODEL_NAME` — e.g., `"Qwen/Qwen2.5-7B-Instruct"`. Hugging Face downloads the model weights if they're not in `hf_cache/`
- `quantization_config=bnb_config` — applies the 4-bit quantization defined above
- `dtype=torch.bfloat16` — non-quantized layers (norms, embeddings) use bfloat16
- `device_map={"": local_rank}` — puts the entire model on this process's GPU. The `""` key means "the whole model"
- `attn_implementation="flash_attention_2"` — uses Flash Attention 2 for the attention layers. Required for packing to work correctly (prevents cross-contamination between packed samples)

### Preparing for LoRA training

```python
model = prepare_model_for_kbit_training(model)
model.config.use_cache = False
```

- `prepare_model_for_kbit_training` — freezes the quantized weights, enables gradient computation for the input embeddings, and casts layer norms to float32 for numerical stability
- `use_cache = False` — disables the key-value cache used during inference. The cache is incompatible with gradient checkpointing (which recomputes activations during backprop)

### Tokenizer setup

```python
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
```

- `use_fast=True` — uses the Rust-based fast tokenizer (faster than the Python one)
- `pad_token = eos_token` — many models don't define a pad token. Setting it to the end-of-sequence token is a common workaround. Padding is needed when batching sequences of different lengths
- `padding_side = "right"` — adds padding to the right (end) of sequences. For causal LMs, left-padding can interfere with attention masks during training

### LoRA configuration

```python
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "v_proj"],
)
```

- `r=16` — rank of the LoRA matrices. Each adapted layer gets two small matrices (A: original_dim x 16, B: 16 x original_dim). Higher rank = more capacity but more memory
- `lora_alpha=32` — scaling factor. The LoRA output is multiplied by `alpha/r` (here: 32/16 = 2). Convention is `alpha = 2 * r`
- `lora_dropout=0.05` — 5% dropout on the LoRA layers for regularization
- `bias="none"` — don't train bias terms (rarely worth the extra parameters)
- `task_type="CAUSAL_LM"` — tells PEFT this is a causal language model (next-token prediction)
- `target_modules=["q_proj", "v_proj"]` — only add adapters to the query and value projection layers in the attention mechanism. These are the minimum layers that capture meaningful fine-tuning signal. Adding more (k_proj, o_proj, gate_proj, up_proj, down_proj) increases capacity but uses more memory

### Applying LoRA

```python
model = get_peft_model(model, lora_config)
```

Wraps the model: injects LoRA adapter matrices into every `q_proj` and `v_proj` layer throughout the model. Only the adapter weights are trainable; everything else is frozen.

### Dataset loading

```python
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
```

**Text mode:** `load_dataset("text", ...)` reads the file line by line, creating a dataset with a single `"text"` column. Each row is one line from the file.

**JSON mode:** `load_dataset("json", ...)` reads the JSONL file, creating a dataset with a `"messages"` column (the chat conversations).

`formatting_prompts_func` is a callback that `SFTTrainer` calls on each batch. It uses the tokenizer's `apply_chat_template` to convert the structured messages into the model's expected format. For Qwen, this produces ChatML:

```
<|im_start|>system
You are a helpful Reddit commenter...<|im_end|>
<|im_start|>user
<tx> Some title <sx> Some text<|im_end|>
<|im_start|>assistant
Some response<|im_end|>
```

`tokenize=False` means it returns a string (not token IDs) — the trainer handles tokenization later. `add_generation_prompt=False` means don't add a trailing `<|im_start|>assistant\n` — we're training, not generating.

### Training arguments

```python
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACC,
```

- `output_dir` — where checkpoints and the final adapter are saved
- `num_train_epochs=3` — pass through the entire dataset 3 times
- `per_device_train_batch_size=1` — process 1 example at a time per GPU (limited by VRAM)
- `gradient_accumulation_steps=4` — accumulate gradients over 4 steps before updating weights. Effective batch size = 1 (batch) x 2 (GPUs) x 4 (accumulation) = 8

```python
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
```

- `learning_rate=2e-4` — step size for weight updates. QLoRA tolerates higher learning rates than full fine-tuning because only the small adapters are being updated
- `lr_scheduler_type="cosine"` — the learning rate follows a cosine curve: ramps up during warmup, then smoothly decays toward 0. Preferred over linear decay for LLMs
- `warmup_ratio=0.03` — spend the first 3% of training steps ramping the learning rate from 0 to the target. Prevents early instability

```python
    logging_steps=10,
    save_steps=500,
    save_total_limit=2,
```

- `logging_steps=10` — print loss, grad_norm, learning rate every 10 steps
- `save_steps=500` — save a checkpoint every 500 steps
- `save_total_limit=2` — keep only the 2 most recent checkpoints (older ones are deleted to save disk space)

```python
    bf16=True,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
```

- `bf16=True` — use bfloat16 precision for training computations (matches the model's compute dtype)
- `gradient_checkpointing=True` — don't store intermediate activations during the forward pass; recompute them during backpropagation. Uses ~60% less memory at the cost of ~20% slower training
- `optim="paged_adamw_8bit"` — uses bitsandbytes' 8-bit AdamW optimizer. Stores optimizer state in 8-bit instead of 32-bit (2x less memory), and "paged" means it can offload rarely-accessed optimizer state to CPU RAM if GPU memory runs low

```python
    report_to="none",
    max_length=MAX_SEQ_LEN,
    packing=IS_TEXT,
    dataset_text_field="text" if IS_TEXT else None,
    deepspeed="ds_config.json",
)
```

- `report_to="none"` — don't send metrics to Weights & Biases, TensorBoard, etc.
- `max_length=2048` — truncate or pad sequences to this length. Longer sequences use quadratically more memory in attention
- `packing=IS_TEXT` — when True (text mode), concatenates multiple short samples into a single 2048-token sequence to avoid wasting compute on padding. Only safe with Flash Attention
- `dataset_text_field="text"` — tells the trainer which column in the dataset contains the text (for text mode). For JSON mode, the formatting function handles this
- `deepspeed="ds_config.json"` — path to the DeepSpeed configuration file

### Trainer creation and training

```python
trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    formatting_func=None if IS_TEXT else formatting_prompts_func,
    args=training_args,
)
```

- `model` — the quantized model with LoRA adapters
- `processing_class=tokenizer` — the tokenizer used to convert text to token IDs
- `train_dataset` — the loaded dataset
- `formatting_func` — for JSON mode, the function that converts messages to the chat template string. For text mode, `None` (the text is used as-is)

```python
trainer.train()
trainer.save_model(OUTPUT_DIR)
```

`trainer.train()` runs the full training loop. `trainer.save_model()` saves only the LoRA adapter weights (not the full model) to `OUTPUT_DIR`. This produces `adapter_model.safetensors` (~10 MB) and `adapter_config.json`.

---

## ds_config.json

```json
{
    "bf16": {
        "enabled": true
    },
    "fp16": {
        "enabled": false
    },
```

Use bfloat16 precision, not float16. Must match the `bf16=True` in training args.

```json
    "zero_optimization": {
        "stage": 2,
        "allgather_partitions": true,
        "allgather_bucket_size": 500000000,
        "overlap_comm": true,
        "reduce_scatter": true,
        "reduce_bucket_size": 500000000,
        "contiguous_gradients": true
    },
```

**ZeRO Stage 2** partitions **optimizer states and gradients** across GPUs. Each GPU only stores its share of these, rather than a full copy. This roughly halves optimizer memory per GPU.

- `allgather_partitions` / `reduce_scatter` — use efficient collective operations to gather/scatter partitioned data
- `allgather_bucket_size` / `reduce_bucket_size` — 500 MB buckets for communication batching. Larger = fewer communications but more memory
- `overlap_comm=true` — overlap GPU computation with inter-GPU communication (pipeline the two)
- `contiguous_gradients=true` — store gradients in a contiguous memory block (avoids fragmentation)

(ZeRO Stage 3 would also partition the model weights themselves — more memory savings but slower due to extra communication. Not needed for QLoRA since the model is already compressed to 4-bit.)

```json
    "gradient_clipping": "auto",
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto",
    "gradient_accumulation_steps": "auto",
```

All set to `"auto"` — DeepSpeed reads these values from the Hugging Face Trainer's config. This avoids duplicating values between `ds_config.json` and `train.py`.

---

## merge.py

```python
import os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
```

Only three imports needed — no training libraries.

```python
MODEL_NAME   = os.getenv("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
OUTPUT_DIR   = os.getenv("OUTPUT_DIR", "/outputs")
MERGED_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "merged")
```

Reads the same `MODEL_NAME` and `OUTPUT_DIR` as `train.py`. The merged model goes into a `merged/` subdirectory.

```python
base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="cpu")
```

Loads the original base model in float16 on CPU. No quantization here — we need full-precision weights to merge into. CPU is used because merging doesn't require GPU computation and avoids VRAM limitations.

```python
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
```

Loads the tokenizer from the same base model.

```python
peft_model = PeftModel.from_pretrained(base_model, OUTPUT_DIR, device_map="cpu")
```

`PeftModel.from_pretrained` takes the base model and loads the LoRA adapters from `OUTPUT_DIR` (where `train.py` saved them). This creates a model where the LoRA adapters sit on top of the base weights.

```python
merged = peft_model.merge_and_unload()
```

This is the key operation. For each adapted layer, it computes `original_weight + (B @ A) * (alpha / r)` and writes the result back into the weight matrix. Then it removes the LoRA adapter wrapper entirely. The result is a standard model with no PEFT dependencies.

```python
merged.save_pretrained(MERGED_OUTPUT_DIR)
tokenizer.save_pretrained(MERGED_OUTPUT_DIR)
```

Saves the full merged model weights (as `.safetensors` shard files) and the tokenizer files to `outputs/merged/`. This directory is a complete, self-contained HuggingFace model.

---

## inference.py

```python
MODEL_PATH = "/outputs/merged"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    device_map="auto"
)
```

Loads the merged model. `device_map="auto"` lets HuggingFace decide how to distribute the model across available GPUs (or CPU if no GPU is available).

```python
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer
)
```

Creates a text-generation pipeline — a high-level wrapper that handles tokenization, generation, and decoding in one call.

```python
messages = [
    {"role": "system", "content": "You are a helpful Reddit commenter for r/soccer discussions."}
]
```

Initializes the conversation with the system prompt. This list grows as the conversation continues, giving the model context of prior exchanges.

```python
        messages.append({"role": "user", "content": user_input})

        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
```

Appends the user's input, then formats the entire conversation history using the model's chat template. `add_generation_prompt=True` adds the opening `<|im_start|>assistant\n` tag at the end, which tells the model "now it's your turn to speak."

```python
        outputs = pipe(
            prompt,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_k=50,
            top_p=0.95
        )
```

- `max_new_tokens=256` — generate at most 256 new tokens
- `do_sample=True` — use sampling instead of greedy decoding (greedy always picks the most likely token, which produces repetitive text)
- `temperature=0.7` — scales the probability distribution before sampling. Lower = more conservative/predictable, higher = more random/creative. 0.7 is a moderate middle ground
- `top_k=50` — only consider the 50 most likely tokens at each step
- `top_p=0.95` — nucleus sampling: only consider tokens whose cumulative probability adds up to 95%. This adapts dynamically — sometimes 10 tokens cover 95%, sometimes 100 do

```python
        full_response = outputs[0]["generated_text"]
        assistant_response = full_response[len(prompt):].strip()
```

The pipeline returns the full text (prompt + generated text). We slice off the prompt by character count to extract just the model's response.

```python
        messages.append({"role": "assistant", "content": assistant_response})
```

Appends the model's response to the conversation history so the next turn has full context.

---

## run_gguf_conversion.sh

```bash
docker compose run qlora-trainer python /llama.cpp/convert_hf_to_gguf.py /outputs/merged \
  --outfile /outputs/model.gguf \
  --outtype f16
```

Runs `llama.cpp`'s conversion script inside the Docker container. It reads the HuggingFace model from `/outputs/merged` and writes a single GGUF file. `--outtype f16` stores weights in 16-bit float (same precision as the merged model). The GGUF format bundles the weights, tokenizer, and model architecture into one portable file.

---

## create_ollama.sh and Modelfile

### create_ollama.sh

```bash
MODEL_NAME=${1:-fine-tuned-model}
MODELFILE=${2:-Modelfile}
```

Accepts two optional arguments with defaults. `${1:-fine-tuned-model}` means "use the first argument, or `fine-tuned-model` if none given."

```bash
if [ ! -f "$MODELFILE" ]; then
    echo "Error: Modelfile '$MODELFILE' not found"
    exit 1
fi
```

Checks that the Modelfile exists before proceeding.

```bash
ollama create "$MODEL_NAME" -f "$MODELFILE"
ollama run "$MODEL_NAME"
```

`ollama create` registers the model with Ollama's local registry, reading the GGUF path and configuration from the Modelfile. `ollama run` starts an interactive chat session. This runs on the **host**, not in Docker — Ollama must be installed on your machine.

### Modelfile

```
FROM ./outputs/model.gguf
```

Points to the GGUF file.

```
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ .Response }}<|im_end|>
"""
```

The chat template in Go template syntax (Ollama uses Go). This must match the model's expected format. Qwen uses ChatML, which wraps each turn in `<|im_start|>role` / `<|im_end|>` tags. If you fine-tune a different model family (Llama, Mistral, etc.), you must replace this template.

```
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
```

Stop tokens — when the model generates one of these, Ollama knows the response is complete and stops generating.

```
SYSTEM "You are a helpful Reddit commenter for r/soccer discussions."
```

The default system prompt. Sent at the beginning of every conversation. Change this to match whatever system prompt you used in your training data.
