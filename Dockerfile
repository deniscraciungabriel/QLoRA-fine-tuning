FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel

ENV CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH \
    HF_HOME=/hf_cache \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TORCH_CUDA_ARCH_LIST="8.6"      ## used for the NVIDIA RTX A4000, modify is needed

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

ENV NUM_GPUS=2

# CMD ["bash", "-lc", "torchrun --nproc_per_node=${NUM_GPUS} /app/train.py"]
