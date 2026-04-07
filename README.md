# QLoRA Fine-Tuning Pipeline

A pipeline for fine-tuning a large language model using QLoRA (Quantized Low-Rank Adaptation). The default example trains Qwen2.5-7B-Instruct to participate in r/soccer Reddit discussions, but the pipeline works with any base model and any dataset in CSV or plain-text format.

The project is fully containerized with Docker and covers every stage: data preparation, distributed training, weight merging, GGUF conversion, and Ollama deployment.

---

## Project Structure

```
.
├── app/
│   ├── train.py                 # QLoRA fine-tuning with PEFT + TRL + DeepSpeed
│   ├── merge.py                 # Merge LoRA adapters into the base model
│   ├── inference.py             # Interactive chat with the merged model
│   ├── dataset_conversion.py   # Convert CSV → JSONL chat format
│   ├── generate_qa.py          # Generate Q&A pairs from plain text via local LLM
│   ├── ds_config.json           # DeepSpeed ZeRO-2 configuration
│   └── soccer_reddit.csv        # Example dataset (r/soccer posts + comments)
├── data/                        # Processed training data (JSONL or plain text)
├── outputs/                     # LoRA checkpoints, merged model, GGUF file
├── hf_cache/                    # Hugging Face model cache
├── llama.cpp/                   # Git submodule — used for GGUF conversion
├── Modelfile                   # Ollama Modelfile for the example fine-tune
├── Dockerfile
├── docker-compose.yaml
├── requirements.txt
├── .env.example                 # Environment variable template
├── run_generate_qa.sh           # Generate Q&A training data from plain text
├── run_training.sh              # Run distributed training
├── run_merge.sh                 # Merge LoRA adapters into base model
├── run_chat.sh                  # Chat with the merged HuggingFace model
├── run_gguf_conversion.sh       # Convert merged model to GGUF format
├── create_ollama.sh             # Register and run the model with Ollama
├── TRAINING_GUIDE.md            # Hyperparameter reference and troubleshooting
├── THEORY.md                    # Conceptual explanation of QLoRA and the pipeline
└── CODE_WALKTHROUGH.md          # Line-by-line code explanation with library docs
```

---

## Prerequisites

- Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- At least one NVIDIA GPU (the default config expects 2; adjust `NUM_GPUS` for your setup)
- A Hugging Face account and access token (to download the base model)
- Ollama installed on the host (only needed for the Ollama deployment step)

---

## Pipeline Overview

```
CSV / plain-text dataset
        │
        ▼ (dataset_conversion.py — for CSV only)
    JSONL dataset
        │
        ▼ (train.py — torchrun + DeepSpeed ZeRO-2)
  LoRA adapter weights   ←  4-bit quantized base model
        │
        ▼ (merge.py)
    Merged model (HuggingFace format)
        │
        ├──▶ inference.py  →  interactive chat (HF pipeline)
        │
        ▼ (run_gguf_conversion.sh — llama.cpp)
    model.gguf
        │
        ▼ (create_ollama.sh)
    Ollama model  →  interactive chat (Ollama)
```

---

## Step-by-Step Usage

### 1. Clone and initialize submodules

```sh
git clone --recurse-submodules <repo-url>
# If you already cloned without submodules:
git submodule update --init --recursive
```

### 2. Configure environment

```sh
cp .env.example .env.dev
```

Edit `.env.dev` and fill in your values:

| Variable | Description | Default |
|----------|-------------|---------|
| `HF_TOKEN` | HF access token (required) | — |
| `MODEL_NAME` | Base model to fine-tune | `meta-llama/Llama-3.1-8B-Instruct` |
| `DATASET_PATH` | Path to training data inside the container | `/data/file.jsonl` |
| `OUTPUT_DIR` | Where to save adapters and checkpoints | `/outputs` |
| `MAX_SEQ_LEN` | Maximum token sequence length | `2048` |
| `BATCH_SIZE` | Per-GPU batch size | `1` |
| `GRAD_ACC` | Gradient accumulation steps | `4` |
| `LEARNING_RATE` | Learning rate | `2e-4` |
| `NUM_EPOCHS` | Training epochs | `3` |
| `NUM_GPUS` | Number of GPUs for `torchrun` | `2` |

**Dataset format:** set `DATASET_PATH` to a `.jsonl` file containing chat-formatted training data.

### 3. Data preparation

The training script expects JSONL with chat messages (system/user/assistant). You have three ways to produce this depending on your source data:

**From a CSV** (e.g., the included `soccer_reddit.csv` with `title`, `submission_text`, `comment` columns):

```sh
docker compose run --rm qlora-trainer sh -c \
  "python /app/dataset_conversion.py /app/soccer_reddit.csv /data/soccer_reddit.jsonl"
```

**From plain text** (a book, document, etc.) — generates Q&A pairs using a local Ollama model:

```sh
./run_generate_qa.sh /data/bible_raw.txt /data/bible_qa.jsonl
```

This splits the text into chunks, sends each to a local LLM (default: `qwen3:32b` via Ollama), and asks it to generate question-answer pairs. Options:

```sh
./run_generate_qa.sh /data/book.txt /data/book_qa.jsonl \
  --model gemma4:26b \
  --pairs 7 \
  --chunk-size 2000 \
  --system-prompt "You are an expert on this book."
```

| Flag | Description | Default |
|------|-------------|---------|
| `--model` | Ollama model to use for generation | `qwen3:32b` |
| `--pairs` | Number of Q&A pairs per chunk | `5` |
| `--chunk-size` | Chunk size in characters | `1500` |
| `--system-prompt` | System prompt to include in training data | `You are a helpful assistant.` |

Requires Ollama running on the host with a model pulled.

**Manual JSONL** — write your own, one JSON object per line:

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

After generating, set `DATASET_PATH` in `.env.dev` to point at the JSONL file (e.g., `/data/bible_qa.jsonl`).

### 4. Back up previous outputs (if retraining)

Training writes adapter weights, checkpoints, and tokenizer files to `outputs/`. If you already have results from a previous fine-tune (e.g., a different dataset or model), they will be overwritten. Back them up first:

```sh
mv outputs outputs_previous_run
```

The merged model in `outputs/merged/` and the GGUF file `outputs/model.gguf` will also be overwritten by later pipeline steps if you don't move them.

### 5. Train

```sh
./run_training.sh
```

This runs `torchrun --nproc_per_node=$NUM_GPUS train.py` inside the Docker container. Training uses:
- 4-bit NF4 quantization (bitsandbytes)
- LoRA adapters on `q_proj` and `v_proj` (rank 16, alpha 32)
- DeepSpeed ZeRO-2 for multi-GPU gradient and optimizer partitioning
- Paged AdamW 8-bit optimizer
- Cosine learning rate schedule with 3% warmup
- Gradient checkpointing to reduce VRAM usage

Adapter weights and checkpoints are saved to `outputs/`.

See [TRAINING_GUIDE.md](TRAINING_GUIDE.md) for hyperparameter recommendations, metrics to monitor, and a troubleshooting table.

### 6. Merge adapter weights

```sh
./run_merge.sh
```

Merges the LoRA adapter weights back into the base model, producing a standalone HuggingFace model in `outputs/merged/`. This is required for both the HF inference script and the GGUF conversion.

### 7. Chat with the merged model (HuggingFace)

```sh
./run_chat.sh
```

Starts an interactive session using the merged model via the HuggingFace `transformers` pipeline. Type `exit` or `quit` to end the session.

### 8. Convert to GGUF (for CPU / Ollama inference)

```sh
./run_gguf_conversion.sh
```

Uses `llama.cpp`'s `convert_hf_to_gguf.py` to convert `outputs/merged/` to `outputs/model.gguf` in F16 format (~15 GB for a 7B model).

### 9. Deploy with Ollama

```sh
./create_ollama.sh [model-name] [modelfile]
# Defaults: model-name=fine-tuned-model, modelfile=Modelfile
```

Registers the GGUF model with Ollama using the provided Modelfile, then launches an interactive Ollama session.

Before running this, edit the `Modelfile` to match your fine-tuned model (see section below).

---

## Modelfile

The `Modelfile` tells Ollama how to load and run your GGUF model. You must edit it to match the base model you fine-tuned and the task you trained it for.

The included Modelfile ships configured for the r/soccer example on Qwen2.5:

```
FROM ./outputs/model.gguf
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ .Response }}<|im_end|>
"""
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
SYSTEM "You are a helpful Reddit commenter for r/soccer discussions."
```

Each line explained:

| Line | Purpose |
|------|---------|
| `FROM ./outputs/model.gguf` | Path to the GGUF file. Only change this if you moved or renamed the file. |
| `TEMPLATE """..."""` | The chat template — controls how system, user, and assistant turns are formatted. This must match the template the base model was trained with. The example uses **ChatML** (the format Qwen uses). If you fine-tune a Llama model, you need the Llama chat template instead. |
| `PARAMETER stop "<\|im_start\|>"` | Stop tokens — tell the model when to stop generating. These are model-specific. ChatML models use `<\|im_start\|>` and `<\|im_end\|>`. |
| `SYSTEM "..."` | The default system prompt. This should match (or be compatible with) the system prompt used during training. |

### What to change when you switch models or tasks

- **Different base model (e.g., Llama instead of Qwen):** replace the `TEMPLATE` and `PARAMETER stop` lines with the correct chat template and stop tokens for that model family. You can find these in the model's documentation on Hugging Face, or by running `ollama show <model> --modelfile` on an existing Ollama model of the same family.
- **Different task:** change the `SYSTEM` line to match the system prompt you used in your training data.

---

## Key Configuration Files

- **`app/ds_config.json`** — DeepSpeed ZeRO-2 settings (bucket sizes, bf16, gradient clipping). Edit if you change the optimizer or need ZeRO-3.
- **`Modelfile`** — Ollama Modelfile. Defines the chat template, stop tokens, and system prompt. Must be edited to match your base model and task (see above).
- **`docker-compose.yaml`** — GPU allocation (default: 2), shared memory (16 GB), and volume mounts. Adjust GPU count here to match your hardware.

---

## Output Artifacts

| Path | Description |
|------|-------------|
| `outputs/adapter_model.safetensors` | LoRA weight deltas (~10 MB) |
| `outputs/checkpoint-*/` | Intermediate training checkpoints |
| `outputs/merged/` | Full merged model (HuggingFace format) |
| `outputs/model.gguf` | GGUF model for CPU/Ollama inference |
