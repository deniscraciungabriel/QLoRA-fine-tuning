# Fine-Tuning Theory: Concepts and How They Work

This document explains the **theory** behind each stage of the pipeline — what QLoRA is, why it exists, and how each technique works conceptually. No code here; for the code-level walkthrough, see [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md).

It assumes you know what fine-tuning is in general (teaching a pre-trained model new behavior on a specific dataset) but have never done it yourself. No experience required.

---

## The Big Picture

You start with a large language model that someone else already trained — in this case, **Qwen2.5-7B-Instruct**, a 7-billion-parameter model trained by Alibaba on enormous amounts of internet text. That model is smart, but it doesn't know how to sound like an r/soccer Reddit commenter.

Your goal is to take that model and teach it a new personality and style using a dataset of real Reddit comments. The challenge is that a 7-billion-parameter model is very large — loading it onto a typical GPU and training it normally would require far more memory than most hardware has.

This project solves that with a technique called **QLoRA**. The pipeline then lets you run the result either through Python directly or through Ollama, a local inference tool.

---

## Why You Can't Just Train It Normally

A 7B-parameter model stores its weights in 32-bit floating point numbers by default, which takes about 28 GB of GPU memory just to load — before you even start training. Training requires additional memory for gradients and optimizer state, pushing the real requirement above 80 GB.

Most workstations and even professional GPUs top out at 24 GB per card.

QLoRA solves this with two tricks:

### Trick 1: Quantization

Instead of storing each weight as a 32-bit number, we compress it down to 4 bits — a technique called **4-bit quantization** (specifically NF4, Normal Float 4). This shrinks the model from ~28 GB to roughly 7 GB, making it fit on a single professional GPU or two consumer GPUs.

The catch: quantized models lose some precision. You can read from the quantized model efficiently, but writing to it during training is unreliable. So you never directly modify the quantized weights.

### Trick 2: LoRA (Low-Rank Adaptation)

Instead of touching the original weights at all, you add a small set of new trainable matrices on top of specific layers. These are called **LoRA adapters**.

Here's the intuition. A neural network layer is a matrix. Changing that matrix during fine-tuning means changing millions of numbers. LoRA observes that the *change* you actually want to make tends to have a low-rank structure — meaning it can be approximated as the product of two much smaller matrices. Instead of training the big matrix, you train two small ones (called A and B) whose product approximates the change you want.

For a 7B model, the original weight matrix for one layer might be 4096×4096 = 16 million numbers. With LoRA rank 16, you instead train two matrices: 4096×16 and 16×4096 — about 131,000 numbers. That's 120× fewer parameters per layer.

This project adds LoRA adapters to the query and value projection layers (`q_proj`, `v_proj`) inside the transformer's attention mechanism. Everything else in the model stays frozen.

**QLoRA = 4-bit quantization + LoRA training on top.** The quantized model answers requests during training; the LoRA adapters learn the fine-tuning signal.

---

## Stage 1: Data Preparation

**File:** `app/dataset_conversion.py`

The raw dataset is a CSV file with ~540,000 rows from r/soccer. Each row has:
- `title` — the post title
- `submission_text` — the post body
- `comment` — a comment response

The training script doesn't understand CSV. It expects data formatted as a **conversation in JSON**:

```json
{
  "messages": [
    {"role": "system",    "content": "You are a helpful Reddit commenter for r/soccer discussions."},
    {"role": "user",      "content": "<tx> Match Thread: Liverpool vs Arsenal <sx> Who wins?"},
    {"role": "assistant", "content": "Liverpool at home, 2-1 I reckon."}
  ]
}
```

The conversion script reads each CSV row and writes it as one JSON object in this format, one per line — a format called JSONL (JSON Lines). The result is `data/soccer_reddit.jsonl` with ~98,000 training examples.

The `system` message is a permanent instruction that shapes the model's personality. The `user` message is the Reddit post. The `assistant` message is what the model is trained to produce.

**Plain text alternative:** the pipeline also supports plain text files (like a book). If you point `DATASET_PATH` at a `.txt` file, the trainer skips this step entirely and feeds the raw text directly, packing it into chunks.

---

## Stage 2: Training

**File:** `app/train.py`  
**Entry point:** `run_training.sh`

This is the main event. Here's what happens:

### Loading the base model in 4-bit

The base model (Qwen2.5-7B-Instruct) is downloaded from Hugging Face and loaded into GPU memory using 4-bit NF4 quantization. This makes it fit in memory. Computations internally still use 16-bit precision (bfloat16) — the quantization is only for storage.

### Adding LoRA adapters

The model is then prepared for training with `prepare_model_for_kbit_training()`, which sets up the quantized layers to receive gradients from the LoRA adapters above them.

LoRA adapters are added with these settings:
- **Rank (r=16):** the size of the small A and B matrices
- **Alpha (32):** a scaling factor, kept at 2× rank by convention
- **Dropout (0.05):** slight regularization to prevent overfitting
- **Target modules:** `q_proj` and `v_proj` only — the attention query and value projections

Only the adapter weights have gradients enabled. The quantized base model weights are frozen.

### Distributed training across two GPUs

Training is launched with `torchrun --nproc_per_node=2`, which starts two identical Python processes — one per GPU. Each process handles a separate batch of data simultaneously.

To coordinate between them, the project uses **DeepSpeed ZeRO stage 2**. ZeRO (Zero Redundancy Optimizer) partitions the optimizer state and gradients across the GPUs instead of duplicating them on each one. This roughly halves the optimizer memory per GPU.

### The training loop

The trainer (`SFTTrainer` from the TRL library) runs a standard language model training loop:
1. Take a batch of training examples
2. Feed them through the model (frozen base + LoRA adapters)
3. Compare the model's predictions to the correct next tokens
4. Compute the loss (cross-entropy — how far off was the prediction?)
5. Backpropagate gradients through the LoRA adapters
6. Update only the LoRA adapter weights

**Gradient accumulation (4 steps):** instead of updating weights after every single batch, the trainer accumulates gradients over 4 batches before applying them. With batch size 1 per GPU and 2 GPUs, this gives an effective batch size of 8 — larger batches produce more stable gradient estimates.

**Gradient checkpointing:** normally, training stores all intermediate activations in memory so they can be used during backpropagation. Gradient checkpointing trades compute for memory: it discards those activations and recomputes them during the backward pass. Slower, but much lower memory use.

The optimizer is **paged AdamW 8-bit**: a memory-efficient variant of the Adam optimizer that pages rarely used optimizer states to CPU RAM when GPU memory is tight.

The learning rate follows a **cosine schedule**: it starts at 0, ramps up over the first 3% of steps (warmup), then decays smoothly following a cosine curve down toward 0 by the end of training.

Training runs for 3 epochs — meaning it sees all 98,000 examples three times. Checkpoints are saved every 500 steps.

### What gets saved

After training, only the LoRA adapter weights are saved — `adapter_model.safetensors` (~10 MB). The base model is not modified. This is the fine-tuned "knowledge" — a tiny file that sits on top of the large base model.

---

## Stage 3: Merging

**File:** `app/merge.py`  
**Entry point:** `run_merge.sh`

After training, you have:
- The original base model (unchanged, on Hugging Face or cached locally)
- A small LoRA adapter file that contains the learned behavior

To deploy the model conveniently, you merge them together. The merge is arithmetic: the final weight matrix = original weight + (A × B × scale factor), applied layer by layer. The result is a standard full-precision model with no adapters — it behaves exactly as if you had done full fine-tuning.

The merged model is saved to `outputs/merged/` in standard HuggingFace safetensors format (~14 GB for a 7B model in bfloat16). From this point, the adapter file is no longer needed.

---

## Stage 4: Inference (HuggingFace)

**File:** `app/inference.py`  
**Entry point:** `run_chat.sh`

The inference script loads the merged model and runs a chat loop. It maintains a message history (system prompt + past exchanges) and formats everything with the model's chat template before generating a response.

Generation parameters:
- **temperature 0.7** — moderate randomness; lower = more deterministic, higher = more creative
- **top_p 0.95** — nucleus sampling: only sample from the tokens whose cumulative probability reaches 95%
- **top_k 50** — also cap to the 50 most likely tokens at each step
- **max_new_tokens 256** — stop after generating 256 new tokens

---

## Stage 5: GGUF Conversion

**Entry point:** `run_gguf_conversion.sh`  
**Tool:** `llama.cpp`

The merged HuggingFace model can only be loaded efficiently with the PyTorch/transformers stack — that means Python, CUDA, and a GPU. This is fine for a server, but if you want to run the model on a laptop CPU or share it with others, you need a more portable format.

**GGUF** is a binary format developed by the llama.cpp project. It packs the model weights and all necessary metadata (tokenizer, architecture config, chat template) into a single file. GGUF models can be loaded by llama.cpp and Ollama without Python or PyTorch, and they support CPU inference efficiently.

The conversion script uses `llama.cpp`'s `convert_hf_to_gguf.py` to read `outputs/merged/` and write `outputs/model.gguf` in F16 precision (~15 GB).

---

## Stage 6: Ollama Deployment

**Entry point:** `create_ollama.sh`  
**File:** `Modelfile` (Ollama Modelfile)

Ollama is a local inference server that manages models and provides a chat interface. You give it a GGUF file plus a Modelfile, and it registers the model so you can run it with `ollama run`.

The `Modelfile` Modelfile specifies:
- Which GGUF file to use (`outputs/model.gguf`)
- The chat template format (ChatML — the template Qwen uses)
- Stop tokens (`<|im_start|>`, `<|im_end|>`) — tokens that signal the end of a turn
- The system prompt ("You are a helpful Reddit commenter for r/soccer discussions.")

Running `./create_ollama.sh` calls `ollama create soccer-qwen -f Modelfile` to register it, then `ollama run soccer-qwen` to start chatting.

---

## Summary: What Each File Does

| File | What it does |
|------|-------------|
| `dataset_conversion.py` | Turns a CSV into JSONL chat format for training |
| `train.py` | Fine-tunes the base model using QLoRA (4-bit quant + LoRA adapters) |
| `merge.py` | Combines the LoRA adapters into the base model to make a standalone file |
| `inference.py` | Chat interface using the merged HuggingFace model |
| `run_gguf_conversion.sh` | Converts the merged model to a GGUF file via llama.cpp |
| `create_ollama.sh` | Registers and runs the GGUF model with Ollama |
| `ds_config.json` | DeepSpeed settings — controls how gradient/optimizer memory is split across GPUs |
| `Modelfile` | Ollama Modelfile — system prompt, chat template, stop tokens |
| `.env.dev` | Your configuration — model name, dataset path, learning rate, etc. |

---

## Concepts Glossary

**Base model** — A large language model that has already been trained on massive amounts of text. You don't train this from scratch; you fine-tune it.

**Fine-tuning** — Additional training on a smaller, specific dataset to shift the model's behavior toward a target style, domain, or task.

**Quantization** — Representing numbers with fewer bits to reduce memory. 4-bit quantization stores each weight in 4 bits instead of 32, reducing model size by ~8×.

**LoRA (Low-Rank Adaptation)** — A technique that adds small trainable matrices to specific layers instead of modifying the full model weights. Keeps training fast and memory-light.

**QLoRA** — QLoRA = Quantization + LoRA. Load the model in 4-bit to save memory; train only the small LoRA adapters on top.

**Adapter** — The small set of weights that LoRA trains. After training, you can discard them (after merging) or keep them separately and load them on demand.

**SFTTrainer** — Supervised Fine-Tuning Trainer, from the TRL library. Handles the training loop for instruction-following and chat datasets.

**DeepSpeed ZeRO** — A library that partitions optimizer state, gradients, and optionally model weights across multiple GPUs to reduce per-GPU memory usage.

**Gradient accumulation** — Accumulating gradients across multiple batches before doing a weight update. Makes training behave as if you had a larger batch size without using more memory at once.

**Gradient checkpointing** — A memory optimization that recomputes intermediate activations during backpropagation rather than storing them. Trades compute for memory.

**GGUF** — A portable binary model format used by llama.cpp and Ollama. Stores everything needed for inference in one file; works without Python or a GPU.

**Ollama** — A local model server. Manages GGUF models and provides a simple CLI and API for running them.

**Chat template** — A formatting specification that tells the model how a conversation is structured (system message, user turn, assistant turn, stop tokens). Each model family uses a slightly different format.

**Epoch** — One full pass through the training dataset. Three epochs means the model sees every example three times.

**Loss** — A number measuring how wrong the model's predictions are. Lower is better. The training loop tries to minimize this.

**Learning rate** — Controls how large each weight update step is. Too high: training is unstable and diverges. Too low: training is very slow or gets stuck.
