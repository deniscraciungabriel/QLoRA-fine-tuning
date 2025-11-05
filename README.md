# QLoRA Fine-Tuning for an r/soccer Reddit Commenter

This project demonstrates how to fine-tune a large language model (LLM) using QLoRA (Quantized Low-Rank Adaptation) to create a chatbot that can participate in discussions on the r/soccer subreddit.

The project uses Docker for a reproducible environment and includes scripts for data preparation, training, model merging, and interactive chat.

## Project Structure

-   `app/`: Contains the core Python scripts.
    -   [`dataset_conversion.py`](app/dataset_conversion.py): Converts the source CSV data into JSONL format for training.
    -   [`train.py`](app/train.py): Handles the model fine-tuning process using PEFT and TRL.
    -   [`merge.py`](app/merge.py): Merges the trained LoRA adapter with the base model weights.
    -   [`inference.py`](app/inference.py): Runs an interactive chat session with the fine-tuned model.
    -   [`soccer_reddit.csv`](app/soccer_reddit.csv): The raw dataset containing posts and comments from r/soccer.
-   `data/`: Directory for storing the processed dataset.
-   `outputs/`: Directory for storing the trained model adapters and the final merged model.
-   `hf_cache/`: Cache directory for Hugging Face models and datasets.
-   [`Dockerfile`](Dockerfile): Defines the Docker image with all necessary dependencies.
-   [`docker-compose.yaml`](docker-compose.yaml): Configures the Docker service for running the scripts.
-   [`run_*.sh`](run_training.sh): Shell scripts to execute the different stages of the pipeline.
-   [`.env.example`](.env.example): An example file for environment variables.

## How to Use

### Prerequisites

-   Docker
-   NVIDIA GPU with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed.

### 1. Setup

First, create a `.env.dev` file from the example and add your Hugging Face access token. This is required to download the base model.

```sh
cp .env.example .env.dev
# Now, edit .env.dev and add your HUGGINGFACE_TOKEN
```

You can also adjust other parameters like `MODEL_NAME`, `NUM_GPUS`, `BATCH_SIZE`, and `NUM_EPOCHS` in the `.env.dev` file.

### 2. Data Preparation

The training script expects the data in JSONL format. The provided [`app/dataset_conversion.py`](app/dataset_conversion.py) script handles this conversion.

To run the conversion, execute the following command. It will read [`app/soccer_reddit.csv`](app/soccer_reddit.csv) and create [`data/soccer_reddit.jsonl`](data/soccer_reddit.jsonl).

```sh
docker compose run --rm qlora-trainer sh -c "python /app/dataset_conversion.py /app/soccer_reddit.csv /data/soccer_reddit.jsonl"
```

### 3. Model Training

To start fine-tuning the model, run the training script. This will use `torchrun` for distributed training across the number of GPUs specified by `NUM_GPUS` in your `.env.dev` file.

```sh
./run_training.sh
```

The script will save the LoRA adapter weights in the `outputs/` directory.

### 4. Merge Model Weights

After training, merge the LoRA adapter with the base model to create a standalone, fine-tuned model.

```sh
./run_merge.sh
```

This will save the merged model to the `outputs/merged/` directory.

### 5. Chat with the Model

You can now start an interactive chat session with your fine-tuned model.

```sh
./run_chat.sh
```

Type your messages in the console to interact with the bot. To exit, type `quit` or `exit`.