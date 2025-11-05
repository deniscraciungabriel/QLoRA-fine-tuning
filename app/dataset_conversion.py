import csv, json, sys

in_csv = sys.argv[1]
out_jsonl = sys.argv[2]

with open(in_csv, newline='', encoding='utf-8') as f_in, open(out_jsonl, 'w', encoding='utf-8') as f_out:
    reader = csv.DictReader(f_in)
    for row in reader:
        user_text = f"<tx> {row['title']} <sx> {row['submission_text']}"
        assistant_text = row['comment']
        messages = [
            {"role": "system", "content": "You are a helpful Reddit commenter for r/soccer discussions."},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ]
        f_out.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
