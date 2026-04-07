"""
Generate Q&A training data from a plain text file using a local Ollama model.

Splits the text into chunks, sends each chunk to a local LLM, and asks it to
generate question-answer pairs. Outputs a JSONL file ready for fine-tuning.

Usage:
    python generate_qa.py <input.txt> <output.jsonl> [--model MODEL] [--host HOST]
                          [--pairs N] [--chunk-size N] [--system-prompt PROMPT]

Examples:
    python generate_qa.py /data/bible_raw.txt /data/bible_qa.jsonl
    python generate_qa.py /data/bible_raw.txt /data/bible_qa.jsonl --model gemma4:26b --pairs 7
    python generate_qa.py /data/book.txt /data/book_qa.jsonl --system-prompt "You are an expert on this book."
"""

import argparse, json, re, sys, time, urllib.request, urllib.error

DEFAULT_MODEL = "qwen3:32b"
DEFAULT_HOST = "http://host.docker.internal:11434"
DEFAULT_PAIRS = 5
DEFAULT_CHUNK_SIZE = 1500  # characters (~375 tokens)
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."


def parse_args():
    p = argparse.ArgumentParser(description="Generate Q&A pairs from text using a local Ollama model.")
    p.add_argument("input", help="Path to the input text file")
    p.add_argument("output", help="Path to the output JSONL file")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model to use (default: {DEFAULT_MODEL})")
    p.add_argument("--host", default=DEFAULT_HOST, help=f"Ollama API URL (default: {DEFAULT_HOST})")
    p.add_argument("--pairs", type=int, default=DEFAULT_PAIRS, help=f"Q&A pairs per chunk (default: {DEFAULT_PAIRS})")
    p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help=f"Chunk size in characters (default: {DEFAULT_CHUNK_SIZE})")
    p.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT, help=f"System prompt for training data (default: '{DEFAULT_SYSTEM_PROMPT}')")
    return p.parse_args()


def chunk_text(text, chunk_size, overlap=200):
    """Split text into overlapping chunks at paragraph boundaries."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size

        # Try to break at a paragraph boundary
        if end < len(text):
            # Look for a double newline near the end of the chunk
            break_point = text.rfind("\n\n", start + chunk_size // 2, end + overlap)
            if break_point != -1:
                end = break_point
            else:
                # Fall back to a single newline
                break_point = text.rfind("\n", start + chunk_size // 2, end + overlap)
                if break_point != -1:
                    end = break_point

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Advance with some overlap so context isn't lost at boundaries
        start = end

    return chunks


def call_ollama(host, model, prompt, retries=3):
    """Call the Ollama API and return the response text."""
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


def build_prompt(chunk, num_pairs):
    """Build the prompt that asks the LLM to generate Q&A pairs from a chunk."""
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


def extract_json_array(text):
    """Extract a JSON array from the LLM response, handling common issues."""
    # Try to find JSON array in the response
    # First, try direct parse
    text = text.strip()

    # Remove markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    # Remove <think>...</think> blocks (some models include reasoning)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.strip()

    # Try direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass

    # Try to find array within the text
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass

    return None


def main():
    args = parse_args()

    # Read input file
    print(f"Reading {args.input}...", flush=True)
    with open(args.input, "r", encoding="utf-8-sig") as f:
        text = f.read()

    # Chunk the text
    chunks = chunk_text(text, args.chunk_size)
    print(f"Split into {len(chunks)} chunks of ~{args.chunk_size} characters.", flush=True)

    # Test Ollama connection
    print(f"Using model '{args.model}' at {args.host}", flush=True)
    try:
        urllib.request.urlopen(f"{args.host}/api/tags", timeout=5)
    except Exception as e:
        print(f"Error: cannot reach Ollama at {args.host}: {e}", file=sys.stderr)
        print("Make sure Ollama is running. If running inside Docker, the host is 'http://host.docker.internal:11434'.", file=sys.stderr)
        sys.exit(1)

    # Process chunks
    total_pairs = 0
    failed_chunks = 0

    with open(args.output, "w", encoding="utf-8") as f_out:
        for i, chunk in enumerate(chunks):
            print(f"  Chunk {i + 1}/{len(chunks)}...", end=" ", flush=True)

            prompt = build_prompt(chunk, args.pairs)
            try:
                response = call_ollama(args.host, args.model, prompt)
            except Exception as e:
                print(f"FAILED (API error: {e})")
                failed_chunks += 1
                continue

            if not response.strip():
                print(f"SKIPPED (empty response — chunk may not have meaningful content)")
                failed_chunks += 1
                continue

            pairs = extract_json_array(response)
            if not pairs:
                print(f"FAILED (could not parse JSON from response)")
                failed_chunks += 1
                continue

            chunk_pairs = 0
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
                chunk_pairs += 1

            total_pairs += chunk_pairs
            print(f"{chunk_pairs} pairs")

    print(f"\nDone. Generated {total_pairs} Q&A pairs from {len(chunks)} chunks ({failed_chunks} failed).", flush=True)
    print(f"Output: {args.output}", flush=True)


if __name__ == "__main__":
    main()
