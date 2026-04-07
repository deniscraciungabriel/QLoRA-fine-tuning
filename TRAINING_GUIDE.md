# QLoRA Fine-Tuning Guide

## Ideal Hyperparameter Values

### LoRA Configuration

| Parameter | Current | Recommended Range | Notes |
|-----------|---------|-------------------|-------|
| `r` (rank) | 16 | 8–64 | 16 sweet spot; increase for complex tasks or large datasets |
| `lora_alpha` | 32 | 2× rank | Scaling factor; keep alpha = 2r |
| `lora_dropout` | 0.05 | 0.05–0.1 | Higher for small datasets (< 10K examples) |
| `target_modules` | q_proj, v_proj | + k_proj, o_proj, gate/up/down_proj | More modules = more capacity, more memory |
| `bias` | none | none | Rarely worth changing |

**When to increase rank:** task requires stylistic nuance, domain knowledge, or long-range coherence. Diminishing returns above r=64.

---

### Training Hyperparameters

| Parameter | Current | Recommended Range | Notes |
|-----------|---------|-------------------|-------|
| `learning_rate` | 2e-4 | 1e-4 – 3e-4 | QLoRA tolerates higher LR than full fine-tuning |
| `num_train_epochs` | 3 | 1–5 | >3 risks overfitting on datasets < 50K examples |
| `per_device_train_batch_size` | 1 | 1–4 | Bottlenecked by VRAM |
| `gradient_accumulation_steps` | 4 | 4–16 | Target effective batch size of 16–64 |
| `effective batch size` | 8 | 16–64 | = batch × num_gpus × grad_acc |
| `warmup_ratio` | 0.03 | 0.03–0.05 | 3–5% of total steps |
| `lr_scheduler_type` | cosine | cosine / linear | Cosine preferred for LLMs |
| `max_seq_length` | 2048 | 512–4096 | Match your data; shorter = faster |
| `weight_decay` | not set | 0.01–0.1 | Add for regularization on small datasets |
| `optim` | paged_adamw_8bit | paged_adamw_8bit | Best memory/performance tradeoff for QLoRA |

**Effective batch size formula:**
```
effective_batch = BATCH_SIZE × NUM_GPUS × GRAD_ACC
# Current: 1 × 2 × 4 = 8  (aim for 16–64)
```

---

### Quantization

| Setting | Value | Why |
|---------|-------|-----|
| `load_in_4bit` | true | Core QLoRA memory saving (~4× reduction) |
| `bnb_4bit_quant_type` | nf4 | NF4 outperforms fp4 for normal weight distributions |
| `bnb_4bit_compute_dtype` | bfloat16 | More stable than float16 (avoids overflow) |
| `bnb_4bit_use_double_quant` | true | Saves ~0.4 bits/param, negligible quality loss |

---

### Dataset-Specific Recommendations

| Dataset Size | Epochs | Rank | LR |
|---|---|---|---|
| < 5K examples | 5 | 8–16 | 1e-4 |
| 5K–50K examples | 3 | 16 | 2e-4 |
| 50K–500K examples | 1–2 | 16–32 | 2e-4 – 3e-4 |
| > 500K examples | 1 | 32–64 | 3e-4 |

---

## Metrics to Monitor During Training

### Training Loss

This is your primary signal.

| Phase | Expected Behavior |
|-------|-------------------|
| Steps 1–100 (warmup) | Loss decreases quickly, LR ramping up |
| Steps 100–30% of total | Steady decrease, 20–40% drop from starting value |
| 30%–end | Slower decrease, should still improve each epoch |
| End of training | Stable, not rising |

**Target values:**

| Domain | Good Loss | Acceptable | Warning |
|--------|-----------|------------|---------|
| Domain-specific Q&A | < 1.0 | 1.0–1.5 | > 1.5 |
| General text/book | < 1.5 | 1.5–2.0 | > 2.0 |
| Starting loss (first step) | 1.5–3.0 is normal | — | — |

**Perplexity** = `exp(loss)` — lower is better:

| Value | Quality |
|-------|---------|
| < 5 | Excellent |
| 5–10 | Good |
| 10–20 | Acceptable |
| > 20 | Poor |

---

### Gradient Norm (`grad_norm`)

Logged every `logging_steps`. Healthy training keeps this stable.

| Value | Meaning |
|-------|---------|
| 0.1–1.0 | Healthy |
| 1.0–2.0 | Slightly elevated, monitor |
| > 2.0 consistently | Instability — reduce LR by 2–5× |
| Spike then recover | Normal at start of training |
| NaN | Critical — reduce LR by 10× immediately |

---

### Learning Rate Schedule

Verify these checkpoints in your logs:

1. **Warmup phase** (~first 3% of steps): LR should increase from 0 → `LEARNING_RATE`
2. **Cosine decay** (rest of training): LR decreases smoothly toward ~0
3. **Final LR** should be close to 0 (not stuck at peak)

---

### Signs of Good Training

- Loss curve is smooth (not jagged), continuously decreasing
- `grad_norm` stays under 1.0 after warmup
- GPU utilization consistently > 80%
- Each epoch ends lower than the previous one started
- No `NaN` or `inf` in loss logs

---

### Warning Signs and Fixes

| Symptom | Likely Cause | Fix |
|---------|--------------|-----|
| Loss = NaN after first steps | LR too high | Reduce `LEARNING_RATE` by 10× |
| Loss plateau from step 1 | Data format issue, LR too low | Check JSONL format; raise LR |
| Loss oscillates wildly | LR too high or batch too small | Lower LR; increase `GRAD_ACC` |
| Loss spikes mid-training | Gradient explosion | Verify `gradient_clipping` in ds_config.json |
| Loss = 0 immediately | Data leakage or dataset too small | Check data pipeline |
| Training loss ↓ but outputs are repetitive | Overfitting | Reduce epochs; raise dropout |
| Very slow decrease | LR too low or data too diverse | Raise LR slightly; reduce `MAX_SEQ_LEN` |
| OOM / CUDA out of memory | Batch/sequence too large | Reduce `BATCH_SIZE` to 1; reduce `MAX_SEQ_LEN` |

---

### Per-Epoch Checkpoints

At the end of each epoch, compare:

```
Epoch 1 end loss  vs  Epoch 2 end loss  vs  Epoch 3 end loss
```

- **All decreasing**: healthy, training is working
- **Epoch 2 > Epoch 1**: possible overfitting starting — stop after epoch 2
- **Epoch 3 = Epoch 2**: converged, extra epoch wasted compute

If you have a validation split, the training/validation loss gap should stay **< 15%**. A growing gap signals overfitting — stop training early.

---

## Quick Reference Checklist Before Training

- [ ] Effective batch size ≥ 16 (adjust `GRAD_ACC`)
- [ ] `MAX_SEQ_LEN` matches actual data length (don't over-allocate)
- [ ] `LEARNING_RATE` between 1e-4 and 3e-4
- [ ] `lora_alpha` = 2 × `r`
- [ ] Dataset has > 1K examples (< 1K = likely to overfit regardless)
- [ ] System prompt in JSONL matches intended inference system prompt
- [ ] `warmup_ratio` ≥ 0.03
- [ ] DeepSpeed config `gradient_clipping` is set (prevents explosions)
