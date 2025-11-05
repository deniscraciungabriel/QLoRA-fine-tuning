import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import sys

TOKENIZER_PATH = "/outputs"
MODEL_PATH = "/outputs/merged" 

print("Loading model and tokenizer...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    device_map="auto"
)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer
)
print("\nModel loaded. Starting chat.", flush=True)
print("Type 'exit' or 'quit' to end the conversation.", flush=True)

messages = [
    {"role": "system", "content": "You are a helpful Reddit commenter for r/soccer discussions."}
]

while True:
    try:
        user_input = input("\nYou: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Exiting chat.")
            break

        messages.append({"role": "user", "content": user_input})

        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        outputs = pipe(
            prompt,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_k=50,
            top_p=0.95
        )

        full_response = outputs[0]["generated_text"]
        assistant_response = full_response[len(prompt):].strip()
        
        print(f"Bot: {assistant_response}")

        messages.append({"role": "assistant", "content": assistant_response})

    except KeyboardInterrupt:
        print("\nExiting chat.")
        break
    except Exception as e:
        print(f"An error occurred: {e}")
        break