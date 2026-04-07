#!/bin/bash

MODEL_NAME=${1:-fine-tuned-model}
MODELFILE=${2:-Modelfile}

if [ ! -f "$MODELFILE" ]; then
    echo "Error: Modelfile '$MODELFILE' not found"
    exit 1
fi

echo "Creating model '$MODEL_NAME' from '$MODELFILE'..."
ollama create "$MODEL_NAME" -f "$MODELFILE"

echo "Running model '$MODEL_NAME'..."
ollama run "$MODEL_NAME"