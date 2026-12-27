import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch

DOMAIN_SHEET = [
    {"name": "shakes", "tag": "<shakes>", "weight": 1.0, "teacher_persona": "reply as if Polonius", "source": "Gutenberg plays and sonnets"},
    {"name": "kernel", "tag": "<kernel>", "weight": 1.0, "teacher_persona": "grumpy kernel maintainer", "source": "LKML threads, man pages, kernel logs"},
    {"name": "dadshop", "tag": "<dadshop>", "weight": 1.0, "teacher_persona": "dad mid-woodworking, puns mandatory", "source": "dad-joke datasets and workshop manuals"},
    {"name": "discord", "tag": "<discord>", "weight": 2.0, "teacher_persona": "chronically online mod", "source": "synthetic ToS-safe slang corpus"},
    {"name": "commits", "tag": "<commits>", "weight": 1.0, "teacher_persona": "chaotic contributor", "source": "public git messages and synthetic"},
    {"name": "chat", "tag": "<chat>", "weight": 1.0, "teacher_persona": "plain assistant", "source": "distilled giant transcripts"},
    {"name": "issues", "tag": "<issues>", "weight": 1.0, "teacher_persona": "helpful coding assistant", "source": "GitHub issues and pull request discussions"},
]
DOMAINS = [d["name"] for d in DOMAIN_SHEET]
TAGS = {d["name"]: d["tag"] for d in DOMAIN_SHEET}
WEIGHTS = {d["name"]: d["weight"] for d in DOMAIN_SHEET}


@dataclass
class Example:
    text: str
    domain: str
    bridge_from: str | None = None


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_dataset(data_dir, val_fraction=0.05, bridge_weight=0.5, domains=None, seed=0):
    data_dir = Path(data_dir)
    domains = domains or DOMAINS
    rng = random.Random(seed)
    pools = {d: [] for d in domains}
    val = {d: [] for d in domains}
    for d in domains:
        path = data_dir / f"{d}.jsonl"
        if not path.exists():
            continue
        examples = [Example(text=r["text"], domain=d) for r in load_jsonl(path) if r.get("text")]
        rng.shuffle(examples)
        n_val = int(len(examples) * val_fraction)
        if len(examples) >= 2:
            n_val = max(1, n_val)
        n_val = min(n_val, max(0, len(examples) - 1))
        val[d] = examples[:n_val]
        pools[d] = [(e, WEIGHTS.get(d, 1.0)) for e in examples[n_val:]]
    bridge_path = data_dir / "bridges.jsonl"
    if bridge_path.exists():
        for row in load_jsonl(bridge_path):
            target, source = row.get("to"), row.get("from")
            if target in pools and source in DOMAINS and row.get("text"):
                ex = Example(text=row["text"], domain=target, bridge_from=source)
                pools[target].append((ex, WEIGHTS.get(target, 1.0) * bridge_weight))
    return pools, val


def encode_examples(examples, tokenizer, seq_len, max_examples=64):
    rows = []
    for e in examples[:max_examples]:
        ids = tokenizer.encode(e.text, domain_tag=TAGS[e.domain])[: seq_len + 1]
        if len(ids) >= 8:
            rows.append(ids)
    return rows


class MixtureSampler:
    def __init__(self, pools, tokenizer, seq_len, seed=0):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.flat = [(ex, w) for pool in pools.values() for ex, w in pool]
        if not self.flat:
            raise ValueError("empty dataset: add <domain>.jsonl files to the data dir")
        self.weights = [w for _, w in self.flat]
        self.rng = random.Random(seed)

    def sample_batch(self, batch_size):
        choices = self.rng.choices(self.flat, weights=self.weights, k=batch_size)
        rows, domains = [], []
        for ex, _ in choices:
            ids = self.tokenizer.encode(ex.text, domain_tag=TAGS[ex.domain])
            rows.append(self.tokenizer.tile(ids, self.seq_len))
            domains.append(ex.domain)
        return torch.tensor(rows, dtype=torch.long), domains
