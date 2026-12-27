import argparse
from pathlib import Path

import torch

from src.data import DOMAINS, Example, load_jsonl
from src.lora import (
    HashingStyleClassifier,
    LoRALinear,
    apply_delta,
    apply_lora,
    collect_deltas,
    mix_adapter_deltas,
)
from src.model import ModelConfig, PersonaMoE
from src.tokenizer import ByteTokenizer
from src.train import SPECIALS


def remap_base_state_dict(sd, lora_module_names):
    remapped = {}
    for key, value in sd.items():
        for name in lora_module_names:
            prefix = f"{name}."
            if key.startswith(prefix) and key[len(prefix):] in ("weight", "bias"):
                key = prefix + "base." + key[len(prefix):]
                break
        remapped[key] = value
    return remapped


def main():
    parser = argparse.ArgumentParser(description="Plan B inference: style-classifier-weighted LoRA adapter mixing.")
    parser.add_argument("--base", required=True, help="shared base checkpoint (final.pt)")
    parser.add_argument("--lora-dir", required=True, help="directory of <domain>.pt adapter files")
    parser.add_argument("--data-dir", default=None, help="tagged jsonl dir to fit the style classifier")
    parser.add_argument("--domain", choices=DOMAINS, default=None, help="use a single adapter, skip classifier")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    ckpt = torch.load(args.base, map_location="cpu")
    config = ModelConfig(**ckpt["config"])
    tokenizer = ByteTokenizer(SPECIALS)
    model = PersonaMoE(config)
    first_adapter = next(iter(sorted(Path(args.lora_dir).glob("*.pt"))), None)
    if first_adapter is None:
        raise SystemExit(f"no .pt adapters found in {args.lora_dir}")
    rank = torch.load(first_adapter, map_location="cpu").get("rank", 8)
    apply_lora(model, rank)
    lora_names = [n for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    base_sd = remap_base_state_dict(ckpt["model"], lora_names)

    adapters = {}
    for path in sorted(Path(args.lora_dir).glob("*.pt")):
        adapters[path.stem] = torch.load(path, map_location="cpu")["lora"]

    if args.domain:
        weights_by_domain = {args.domain: 1.0}
    else:
        if not args.data_dir:
            raise SystemExit("classifier mode needs --data-dir (or pass --domain for a single adapter)")
        examples = [
            Example(text=r["text"], domain=d)
            for d in adapters
            for r in load_jsonl(Path(args.data_dir) / f"{d}.jsonl")
            if r.get("text")
        ]
        classifier = HashingStyleClassifier(list(adapters))
        loss = classifier.fit(examples)
        print(f"style classifier trained on {len(examples)} examples (final loss {loss:.3f})")
        weights_by_domain = classifier.predict_proba(args.prompt)
        print("adapter weights:", {d: round(w, 3) for d, w in weights_by_domain.items()})

    deltas = []
    used_domains, used_weights = [], []
    for domain, weight in weights_by_domain.items():
        if domain not in adapters or weight <= 1e-4:
            continue
        model.load_state_dict(base_sd, strict=False)
        model.load_state_dict(adapters[domain], strict=False)
        deltas.append(collect_deltas(model))
        used_domains.append(domain)
        used_weights.append(weight)
    mixed = mix_adapter_deltas(deltas, used_weights)
    model.load_state_dict(base_sd, strict=False)
    apply_delta(model, mixed)

    ids = tokenizer.encode(args.prompt, add_eos=False)
    out = model.generate(
        torch.tensor([ids]), args.max_new_tokens, args.temperature,
        stop_id=tokenizer.eos_id, allowed_ids=tokenizer.generation_ids,
    )
    print(tokenizer.decode(out[0].tolist()[len(ids):]))


if __name__ == "__main__":
    main()
