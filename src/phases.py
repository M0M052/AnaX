import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


def run_module(module, *args):
    run_cmd([sys.executable, "-m", module, *args])


def extra_train_opts(args):
    opts = []
    if getattr(args, "lr", None) is not None:
        opts += ["--lr", args.lr]
    if getattr(args, "early_stop_patience", 0):
        opts += ["--early-stop-patience", args.early_stop_patience]
    return opts


def train_cmd(args, out, bridge_weight=None, extra=()):
    cmd = [
        "--data-dir", args.data_dir, "--out", out, "--preset", args.preset,
        "--steps", args.steps, "--seq-len", args.seq_len, "--eval-every", args.eval_every,
    ]
    if bridge_weight is not None:
        cmd += ["--bridge-weight", bridge_weight]
    cmd += extra_train_opts(args)
    return [*cmd, *extra]


def bench_cmd(args, checkpoint, out):
    return [
        "--checkpoint", checkpoint, "--data-dir", args.data_dir,
        "--seq-len", args.seq_len, "--max-new-tokens", args.max_new_tokens, "--out", out,
    ]


def phase1(args):
    run_cmd([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-k", "TestModel", "-v"])


def demo(args):
    from src.make_data import generate

    root = Path(args.out_root) / "demo"
    data_dir = root / "data"
    print(f"demo: synthetic corpus -> {data_dir}")
    generate(data_dir, n=60, n_bridges=12, seed=0)
    out = root / "run"
    run_module(
        "src.train", "--data-dir", data_dir, "--out", out, "--preset", "tiny",
        "--steps", args.steps, "--seq-len", "128", "--eval-every", "50",
    )
    run_module(
        "src.eval_bench", "--checkpoint", out / "final.pt", "--data-dir", data_dir,
        "--seq-len", "128", "--max-new-tokens", "24", "--out", root / "bench.json",
    )
    report = json.loads((root / "bench.json").read_text())
    print("\ndemo results:")
    print(f"  params: {report['params']:,}")
    for domain, ppl in report.get("per_domain_ppl", {}).items():
        print(f"  ppl {domain}: {ppl:.1f}")
    print(f"  bleed-through rate: {report['purity']['bleed_through_rate']:.2%}")
    print(f"\ndemo artifacts in {root}")
    print("next: python -m src.phases phase2 --preset tiny --steps 20000")


def phase2(args):
    out = Path(args.out_root) / "phase2"
    run_module("src.train", *train_cmd(args, out, extra=("--journal", out / "journal.txt")))
    run_module("src.eval_bench", *bench_cmd(args, out / "final.pt", out / "bench.json"))
    print(f"phase 2 done: baseline + cheap bench metrics in {out}")


def phase3(args):
    root = Path(args.out_root) / "phase3"
    rates = {}
    for mode, weight in [("bridges", args.bridge_weight), ("no_bridges", 0.0)]:
        out = root / mode
        run_module("src.train", *train_cmd(args, out, bridge_weight=weight))
        run_module("src.eval_bench", *bench_cmd(args, out / "final.pt", out / "bench.json"))
        report = json.loads((out / "bench.json").read_text())
        rates[mode] = report["purity"]["bleed_through_rate"]
    delta = rates["bridges"] - rates["no_bridges"]
    comparison = {"bleed_through": rates, "delta_bridges_minus_no_bridges": delta}
    root.mkdir(parents=True, exist_ok=True)
    (root / "comparison.json").write_text(json.dumps(comparison, indent=2))
    print(f"phase 3 done: {json.dumps(comparison)}")
    print("negative delta = bridges reduce bleed-through")


def phase4(args):
    from src.data import DOMAINS, Example, load_jsonl
    from src.lora import HashingStyleClassifier

    root = Path(args.out_root) / "phase4"
    base = Path(args.base) if args.base else Path(args.out_root) / "phase2" / "final.pt"
    if not base.exists():
        raise SystemExit(f"base checkpoint not found: {base} — run phase2 first or pass --base")
    data_dir = Path(args.data_dir)

    if os.environ.get("ANAX_TEACHER_API_KEY"):
        teacher_dir = root / "teacher_data"
        run_module("src.distill", "generate", "--out", teacher_dir, "--examples", args.examples)
        for path in sorted(teacher_dir.glob("*.jsonl")):
            target = data_dir / path.name
            with open(target, "a", encoding="utf-8") as f:
                f.write(path.read_text(encoding="utf-8"))
            print(f"merged teacher examples into {target}")
    else:
        print("ANAX_TEACHER_API_KEY not set — skipping teacher ingestion, using synthetic data")

    adapter_dir = root / "adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    for domain in DOMAINS:
        if not (data_dir / f"{domain}.jsonl").exists():
            continue
        out = root / f"lora_{domain}"
        run_module(
            "src.train", "--data-dir", data_dir, "--out", out, "--init-from", base,
            "--only-domain", domain, "--lora-rank", args.lora_rank, "--preset", args.preset,
            "--steps", args.steps, "--seq-len", args.seq_len, "--eval-every", args.eval_every,
            *extra_train_opts(args),
        )
        shutil.copy(out / "lora_adapter.pt", adapter_dir / f"{domain}.pt")

    examples = {d: [] for d in DOMAINS}
    for domain in DOMAINS:
        path = data_dir / f"{domain}.jsonl"
        if path.exists():
            examples[domain] = [Example(text=r["text"], domain=domain) for r in load_jsonl(path) if r.get("text")]
    train, test = [], []
    for domain, rows in examples.items():
        split = max(1, int(0.8 * len(rows)))
        train.extend(rows[:split])
        test.extend(rows[split:])
    if train and test:
        clf = HashingStyleClassifier(DOMAINS)
        clf.fit(train)
        correct = 0
        for e in test:
            probs = clf.predict_proba(e.text)
            correct += max(probs, key=probs.get) == e.domain
        print(f"style classifier held-out sanity check: {correct}/{len(test)} = {correct / len(test):.2%}")
    print(f"phase 4 done: adapters in {adapter_dir}")
    print(f"try: python -m src.predict --base {base} --lora-dir {adapter_dir} --data-dir {data_dir} --prompt '<your prompt>'")


def phase5(args):
    checkpoint = Path(args.checkpoint) if args.checkpoint else Path(args.out_root) / "phase2" / "final.pt"
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint} — run phase2/phase3 first or pass --checkpoint")
    out = Path(args.out_root) / "phase5" / "bench.json"
    extra = ("--judge",) if args.judge else ()
    run_module("src.eval_bench", *bench_cmd(args, checkpoint, out), *extra)
    print(f"phase 5 done: full report in {out}")


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", default="data")
    common.add_argument("--out-root", default="outputs")
    common.add_argument("--preset", choices=["tiny", "medium", "small"], default="tiny")
    common.add_argument("--steps", type=int, default=500)
    common.add_argument("--seq-len", type=int, default=128)
    common.add_argument("--eval-every", type=int, default=50)
    common.add_argument("--max-new-tokens", type=int, default=48)
    common.add_argument("--lr", type=float, default=None, help="learning rate (default: train.py's 3e-4)")
    common.add_argument("--early-stop-patience", type=int, default=0,
                        help="stop after N evals without mean val ppl improvement (0=disabled)")

    parser = argparse.ArgumentParser(description="One-command phase runners for the AnaX plan.")
    sub = parser.add_subparsers(dest="command", required=True)
    p1 = sub.add_parser("phase1", help="build/test transformer + router (unit tests)")
    p1.set_defaults(func=phase1)
    pd = sub.add_parser("demo", help="end-to-end CPU demo: synthetic data + tiny train + bench (~2 min)")
    pd.add_argument("--out-root", default="outputs")
    pd.add_argument("--steps", type=int, default=200)
    pd.set_defaults(func=demo)
    p2 = sub.add_parser("phase2", parents=[common], help="train baseline + cheap bench metrics")
    p2.set_defaults(func=phase2)
    p3 = sub.add_parser("phase3", parents=[common], help="style-morph bridges A/B comparison")
    p3.add_argument("--bridge-weight", type=float, default=1.0)
    p3.set_defaults(func=phase3)
    p4 = sub.add_parser("phase4", parents=[common], help="teacher ingestion + LoRA adapters")
    p4.add_argument("--base", default=None)
    p4.add_argument("--lora-rank", type=int, default=8)
    p4.add_argument("--examples", type=int, default=200)
    p4.set_defaults(func=phase4)
    p5 = sub.add_parser("phase5", parents=[common], help="full MicroDialectBench + optional blind judge")
    p5.add_argument("--checkpoint", default=None)
    p5.add_argument("--judge", action="store_true")
    p5.set_defaults(func=phase5)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
