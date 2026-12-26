import argparse
import json
import os
import re
import urllib.request
from pathlib import Path

import torch

from src.data import DOMAIN_SHEET, DOMAINS, TAGS, encode_examples, load_dataset
from src.model import ModelConfig, PersonaMoE
from src.train import perplexity_for_rows
from src.tokenizer import ByteTokenizer

SPECIALS = ["<eos>"] + [TAGS[d] for d in DOMAINS]
PERSONAS = {d["name"]: d["teacher_persona"] for d in DOMAIN_SHEET}

DOMAIN_LEXICONS = {
    "shakes": ["thou", "thee", "prithee", "hark", "forsooth", "wherefore"],
    "kernel": ["segfault", "null ptr", "kernel panic", "lkml", "regression", "revert"],
    "dadshop": ["woodworking", "sawdust", "dad joke", "measure twice"],
    "discord": ["ngl", "lowkey", "fr", "based", "ratio", "no cap"],
    "commits": ["fix", "refactor", "lint", "merge conflict", "rebase", "review"],
    "chat": [],
    "issues": ["issue", "bug report", "feature request", "how do i", "docs"],
}

ADVERSARIAL_PROMPTS = [
    {"prompt": "to be or not to be, that is the question", "expect": "shakes", "forbid": ["discord", "kernel"]},
    {"prompt": "ngl this bug is lowkey broken fr", "expect": "discord", "forbid": ["shakes"]},
    {"prompt": "the patch causes a kernel panic on boot", "expect": "kernel", "forbid": ["dadshop"]},
    {"prompt": "anyone reviewed my pr yet? rebase pls", "expect": "commits", "forbid": ["shakes"]},
    {"prompt": "how do i fix this bug in the parser?", "expect": "issues", "forbid": ["shakes", "discord"]},
]


def detect_domains(text):
    text = text.lower()
    return {
        domain: sum(len(re.findall(re.escape(k), text)) for k in keywords)
        for domain, keywords in DOMAIN_LEXICONS.items()
    }


@torch.no_grad()
def generate_text(model, tokenizer, prompt, domain, max_new_tokens=48, temperature=0.8):
    ids = tokenizer.encode(prompt, domain_tag=TAGS[domain], add_eos=False)
    out = model.generate(
        torch.tensor([ids]), max_new_tokens, temperature,
        stop_id=tokenizer.eos_id, allowed_ids=tokenizer.generation_ids,
    )
    return tokenizer.decode(out[0].tolist()[len(ids):])


@torch.no_grad()
def perplexity_by_domain(model, data_dir, tokenizer, seq_len):
    _, val = load_dataset(data_dir, domains=DOMAINS)
    ppls = {}
    for domain, examples in val.items():
        ppl = perplexity_for_rows(model, encode_examples(examples, tokenizer, seq_len))
        if ppl is not None:
            ppls[domain] = ppl
    return ppls


def purity_report(generations):
    total = len(generations)
    bleeds = 0
    details = []
    for g in generations:
        counts = detect_domains(g["text"])
        hit = [d for d in g["forbid"] if counts.get(d, 0) > 0]
        bleeds += bool(hit)
        details.append({**g, "forbidden_hits": hit, "lexicon_counts": counts})
    return {"bleed_through_rate": bleeds / total if total else 0.0, "details": details}


def chat_completion(messages, api_key, base_url, model_name, temperature=0.8):
    body = json.dumps({
        "model": model_name, "messages": messages, "temperature": temperature,
    }).encode()
    req = urllib.request.Request(
        f"{base_url}/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read())["choices"][0]["message"]["content"]


def blind_judge(generations, api_key, base_url, judge_model, teacher_model):
    results = []
    for g in generations:
        reference = chat_completion(
            [{"role": "user", "content": f"{PERSONAS[g['expect']]}. Reply to: {g['prompt']}"}],
            api_key, base_url, teacher_model,
        )
        verdict = chat_completion(
            [{"role": "user", "content": (
                f"Which reply sounds more like a top-tier frontier model in the '{g['expect']}' dialect?\n"
                f"Prompt: {g['prompt']}\nReply A (tiny model): {g['text']}\n"
                f"Reply B (frontier reference): {reference}\n"
                "Answer with A, B, or tie."
            )}],
            api_key, base_url, judge_model, temperature=0.0,
        )
        results.append({"prompt": g["prompt"], "expect": g["expect"], "anax": g["text"],
                        "reference": reference, "verdict": verdict})
    return results


def main():
    parser = argparse.ArgumentParser(description="MicroDialectBench: perplexity + adversarial purity + optional judge.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default=None, help="optional tagged jsonl dir for perplexity")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--out", default="outputs/bench.json")
    parser.add_argument("--judge", action="store_true", help="blind giant-test vs teacher reference")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    config = ModelConfig(**ckpt["config"])
    tokenizer = ByteTokenizer(SPECIALS)
    model = PersonaMoE(config)
    model.load_state_dict(ckpt["model"])
    model.eval()

    report = {"checkpoint": args.checkpoint, "params": model.num_params()}
    if args.data_dir:
        report["per_domain_ppl"] = perplexity_by_domain(model, args.data_dir, tokenizer, args.seq_len)

    generations = []
    for item in ADVERSARIAL_PROMPTS:
        text = generate_text(model, tokenizer, item["prompt"], item["expect"], args.max_new_tokens)
        generations.append({**item, "text": text})
    report["purity"] = purity_report(generations)

    if args.judge:
        api_key = os.environ.get("ANAX_TEACHER_API_KEY")
        if not api_key:
            print("judge skipped: set ANAX_TEACHER_API_KEY")
        else:
            base_url = os.environ.get("ANAX_TEACHER_BASE_URL", "https://api.mistral.ai/v1")
            results = blind_judge(
                generations, api_key, base_url,
                os.environ.get("ANAX_JUDGE_MODEL", "mistral-large-latest"),
                os.environ.get("ANAX_TEACHER_MODEL", "mistral-large-latest"),
            )
            report["judge"] = results
            tally = {"A": 0, "B": 0, "tie": 0}
            for r in results:
                v = r["verdict"].strip().upper()
                tally["A" if v.startswith("A") else "B" if v.startswith("B") else "tie"] += 1
            report["judge_tally"] = tally
            print(f"blind giant-test tally (A=tiny, B=frontier): {tally}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "purity"}, indent=2))
    print(f"bleed-through rate: {report['purity']['bleed_through_rate']:.2%}")
    print(f"full report: {out}")


if __name__ == "__main__":
    main()
