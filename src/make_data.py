import argparse
import json
import random
from pathlib import Path

from src.data import DOMAINS

BANKS = {
    "shakes": {
        "noun": ["maiden", "prince", "ghost", "crown", "letter", "king"],
        "adj": ["fair", "grim", "noble", "treacherous"],
        "verb": ["doth wander", "hath spoken", "doth fear", "hath sworn"],
        "frames": [
            "Hark! {noun} art {adj}.",
            "Prithee, {noun} {verb} hence.",
            "Forsooth, the {noun} is {adj}.",
            "Thou {verb} like a {adj} {noun}.",
        ],
    },
    "kernel": {
        "noun": ["patch", "driver", "module", "syscall", "buffer"],
        "err": ["kernel panic", "segfault", "regression", "null deref"],
        "frames": [
            "The {noun} causes a {err}.",
            "Revert the {noun}, regression in {noun}.",
            "LKML: NAK on the {noun}.",
            "Fix the {err} in {noun} before merge.",
        ],
    },
    "dadshop": {
        "tool": ["saw", "plane", "chisel", "mallet"],
        "verb": ["cut", "sanded", "nailed", "planed"],
        "frames": [
            "I grabbed my {tool} and {verb} it today.",
            "Measure twice, {verb} once with the {tool}.",
            "That {tool} pun was pure sawdust.",
            "Dad joke incoming: my {tool} is feeling sharp.",
        ],
    },
    "discord": {
        "clause": ["this bug is broken", "the deploy is on fire", "my code works on my machine"],
        "frames": [
            "ngl {clause}, fr",
            "{clause} no cap",
            "lowkey {clause}",
            "{clause}, based ratio",
        ],
    },
    "commits": {
        "change": ["the lint error", "the rebase conflict", "the merge conflict", "the flaky test"],
        "frames": [
            "fix: {change}",
            "refactor: {change}",
            "revert: {change} caused a regression",
            "review: {change} needs another pass",
        ],
    },
    "chat": {
        "do": ["help with that", "summarize the doc", "draft the email"],
        "frames": [
            "Sure, here is what I can do to help you.",
            "I can {do}, but I cannot share private data.",
            "Happy to {do} — want me to start?",
            "Here is a clear answer to your question.",
        ],
    },
}

BRIDGE_PAIRS = [
    ("shakes", "chat"),
    ("chat", "discord"),
    ("shakes", "discord"),
    ("kernel", "commits"),
    ("dadshop", "chat"),
    ("discord", "chat"),
]


def sample_text(domain, rng):
    bank = BANKS[domain]
    frame = rng.choice(bank["frames"])
    slots = {key: rng.choice(values) for key, values in bank.items() if key != "frames"}
    return frame.format(**slots)


def generate(out_dir, n, n_bridges, seed):
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for domain in DOMAINS:
        path = out_dir / f"{domain}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for _ in range(n):
                f.write(json.dumps({"text": sample_text(domain, rng)}) + "\n")
        print(f"{domain}: {n} examples -> {path}")
    bridge_path = out_dir / "bridges.jsonl"
    with open(bridge_path, "w", encoding="utf-8") as f:
        for i in range(n_bridges):
            source, target = BRIDGE_PAIRS[i % len(BRIDGE_PAIRS)]
            text = f"{sample_text(source, rng)} {sample_text(target, rng)}"
            f.write(json.dumps({"text": text, "from": source, "to": target}) + "\n")
    print(f"bridges: {n_bridges} code-switched examples -> {bridge_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic starter corpus for all dialects.")
    parser.add_argument("--out", default="data")
    parser.add_argument("--n", type=int, default=200, help="examples per domain")
    parser.add_argument("--bridges", type=int, default=100, help="style-morph bridge examples")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate(args.out, args.n, args.bridges, args.seed)


if __name__ == "__main__":
    main()
