import argparse
import json
import os
import re
import urllib.request
from pathlib import Path

from src.data import DOMAIN_SHEET

REFUSAL_PHRASES = ["i can't", "i cannot", "as an ai", "i'm sorry", "sorry,"]


def filter_examples(lines, min_chars=8, max_chars=280):
    kept = []
    for line in lines:
        line = re.sub(r"^\s*\d+[.)]\s*", "", line).strip()
        if not (min_chars <= len(line) <= max_chars):
            continue
        if any(p in line.lower() for p in REFUSAL_PHRASES):
            continue
        kept.append(line)
    return kept


def teacher_generate(domain, persona, n, api_key, base_url, model_name):
    prompt = (
        f"You are generating synthetic training data. {persona}.\n"
        f"Write {n} short examples of how you would reply in this dialect, one per line, "
        "no numbering, no commentary, no refusal. Synthetic text only."
    )
    body = json.dumps({
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.9,
    }).encode()
    req = urllib.request.Request(
        f"{base_url}/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        content = json.loads(resp.read())["choices"][0]["message"]["content"]
    return filter_examples(content.splitlines())


def cmd_generate(args):
    api_key = os.environ.get("ANAX_TEACHER_API_KEY")
    if not api_key:
        raise SystemExit("set ANAX_TEACHER_API_KEY to run teacher distillation")
    base_url = os.environ.get("ANAX_TEACHER_BASE_URL", "https://api.mistral.ai/v1")
    model_name = os.environ.get("ANAX_TEACHER_MODEL", "mistral-large-latest")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for entry in DOMAIN_SHEET:
        lines = teacher_generate(
            entry["name"], entry["teacher_persona"], args.examples,
            api_key, base_url, model_name,
        )
        path = out_dir / f"{entry['name']}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(json.dumps({"text": line, "domain": entry["name"]}) + "\n")
        print(f"{entry['name']}: {len(lines)} examples -> {path}")


def metrics_to_commits(metrics_path, out_path):
    rows = []
    with open(metrics_path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            ppl = record.get("ppl", {})
            worst = max(ppl, key=ppl.get) if ppl else "chat"
            text = f"fix(persona): step {record['step']} loss={record['loss']:.3f} worst-dialect={worst}"
            rows.append({"text": text, "domain": "commits"})
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{len(rows)} commit-style journal entries -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Multi-teacher distillation + self-journal commits.")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="generate synthetic dialect transcripts from a teacher API")
    gen.add_argument("--out", default="data")
    gen.add_argument("--examples", type=int, default=200)
    com = sub.add_parser("commits", help="convert training metrics into fake commit-message training data")
    com.add_argument("--metrics", required=True)
    com.add_argument("--out", default="data/commits.jsonl")
    args = parser.parse_args()
    if args.command == "generate":
        cmd_generate(args)
    else:
        metrics_to_commits(args.metrics, args.out)


if __name__ == "__main__":
    main()
