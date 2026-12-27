import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data import DOMAINS, TAGS, MixtureSampler, encode_examples, load_dataset
from src.model import ModelConfig, PersonaMoE, config_from_preset
from src.tokenizer import ByteTokenizer

SPECIALS = ["<eos>", "<question>", "<answer>"] + [TAGS[d] for d in DOMAINS]


@torch.no_grad()
def perplexity_for_rows(model, rows):
    if not rows:
        return None
    losses = []
    for ids in rows:
        t = torch.tensor([ids], dtype=torch.long)
        logits, _ = model(t[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), t[:, 1:].reshape(-1))
        losses.append(loss.item())
    return math.exp(sum(losses) / len(losses))


@torch.no_grad()
def evaluate_per_domain(model, val, tokenizer, seq_len):
    model.eval()
    ppls = {}
    for domain, examples in val.items():
        ppl = perplexity_for_rows(model, encode_examples(examples, tokenizer, seq_len))
        if ppl is not None:
            ppls[domain] = ppl
    model.train()
    return ppls


class EarlyStopper:
    def __init__(self, patience):
        self.patience = patience
        self.best = None
        self.bad = 0
        self.best_state = None

    def update(self, metric, model):
        if self.patience <= 0 or metric is None:
            return False
        if self.best is None or metric < self.best:
            self.best = metric
            self.bad = 0
            self.best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            return False
        self.bad += 1
        return self.bad >= self.patience

    def restore(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def main():
    parser = argparse.ArgumentParser(description="Train PersonaMoE on tagged dialect mixtures.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", default="outputs/run")
    parser.add_argument("--preset", choices=["tiny", "medium", "small"], default="tiny")
    parser.add_argument("--init-from", default=None, help="checkpoint to initialize from (shared base for LoRA)")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--aux-weight", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--bridge-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lora-rank", type=int, default=0, help="Plan B: train LoRA adapters instead of the full model")
    parser.add_argument("--only-domain", choices=DOMAINS, default=None, help="train a single dialect (gate 1 or per-domain adapter)")
    parser.add_argument("--journal", default=None, help="optional path for fake-commit training journal")
    parser.add_argument("--early-stop-patience", type=int, default=0,
                        help="stop after N evals without mean val ppl improvement; restores best weights (0=disabled)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = ByteTokenizer(SPECIALS)
    domains = [args.only_domain] if args.only_domain else DOMAINS
    pools, val = load_dataset(
        args.data_dir, val_fraction=args.val_fraction,
        bridge_weight=args.bridge_weight, domains=domains, seed=args.seed,
    )
    sampler = MixtureSampler(pools, tokenizer, args.seq_len, seed=args.seed)

    ckpt = torch.load(args.init_from, map_location="cpu") if args.init_from else None
    if ckpt:
        config = ModelConfig(**ckpt["config"])
    else:
        config = config_from_preset(args.preset, tokenizer.vocab_size)
        active = [d for d in domains if pools.get(d)]
        config.n_experts = max(1, len(active))
        config.top_k = min(2, config.n_experts)
        print(f"domains: {', '.join(active)} ({config.n_experts} experts)")
    model = PersonaMoE(config)
    if ckpt:
        model.load_state_dict(ckpt["model"])
    print(f"params: {model.num_params():,} ({args.preset} preset, vocab={tokenizer.vocab_size})")

    lora_modules = []
    if args.lora_rank > 0:
        from src.lora import apply_lora
        lora_modules = apply_lora(model, args.lora_rank)
        trainable = [p for n, p in model.named_parameters() if "lora_" in n]
    else:
        trainable = list(model.parameters())
    print(f"trainable tensors: {len(trainable)}")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    metrics_path = out / "metrics.jsonl"
    baseline_ppl = {}
    stopper = EarlyStopper(args.early_stop_patience)

    for step in range(1, args.steps + 1):
        input_ids, _ = sampler.sample_batch(args.batch_size)
        logits, aux = model(input_ids[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), input_ids[:, 1:].reshape(-1))
        total = loss + args.aux_weight * aux
        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        if step % args.eval_every == 0 or step == 1:
            ppls = evaluate_per_domain(model, val, tokenizer, args.seq_len)
            record = {"step": step, "loss": loss.item(), "aux": aux.item(), "ppl": ppls}
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            print(json.dumps(record))
            for domain, ppl in ppls.items():
                baseline_ppl.setdefault(domain, ppl)
            if args.journal:
                summary = " ".join(f"{d}={p:.1f}" for d, p in ppls.items())
                with open(args.journal, "a", encoding="utf-8") as f:
                    f.write(f"train(persona): step {step} loss={loss.item():.3f} {summary}\n")
            metric = sum(ppls.values()) / len(ppls) if ppls else None
            if stopper.update(metric, model):
                print(f"early stop at step {step}: no val ppl improvement for {args.early_stop_patience} evals")
                break

    if args.early_stop_patience:
        stopper.restore(model)

    if lora_modules:
        from src.lora import save_lora_adapter
        save_lora_adapter(model, out / "lora_adapter.pt")
    else:
        torch.save({"config": asdict(config), "model": model.state_dict()}, out / "final.pt")

    print("forgetting check (vs first eval, >30% means switch to Plan B):")
    final_ppls = evaluate_per_domain(model, val, tokenizer, args.seq_len)
    for domain, ppl in final_ppls.items():
        if domain in baseline_ppl:
            delta = 100 * (ppl - baseline_ppl[domain]) / baseline_ppl[domain]
            flag = "  <-- FORGETTING, consider LoRA zoo" if delta > 30 else ""
            print(f"  {domain}: {baseline_ppl[domain]:.1f} -> {ppl:.1f} ({delta:+.1f}%){flag}")
    print(f"checkpoint + metrics written to {out}")


if __name__ == "__main__":
    main()
