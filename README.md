# AnaX — PersonaMoE scaffold

AnaX is a from-scratch playground for **tiny language models with personality**: a Mixture-of-Experts
model with per-dialect experts, a learned router, style-morph bridge data, multi-teacher distillation
scripts, a LoRA-per-dialect Plan B, and a micro-dialect purity bench.

**The idea:** small models punch above their weight when data quality beats parameter count (the phi
lesson). AnaX explores that on a CPU: dialect impersonation, a coding-assistant track built from real
repo history, and an honest purity benchmark for models under 100M params.

Everything runs on CPU for smoke tests and demos; serious training benefits from real corpora and
(optionally) a teacher API key. Expect rough edges — this is an active research scaffold, not a
finished product.

**New here?** Jump to [Quick start (CPU)](#quick-start-cpu-5-min) for a 2-minute demo, or the
[coding-assistant track](#coding-assistant-track-real-repo-data) for real repo data.

## Plan → code map

| Plan component | Where |
|---|---|
| Tiny modern arch (RMSNorm, RoPE, SwiGLU, GQA) | `src/model.py` |
| Per-dialect experts + learned router | `src/model.py` (`MoE`), one expert per domain by default |
| Router collapse guard | Switch-style load-balancing aux loss (`--aux-weight`) |
| Domain sheet + oversampling rare dialects | `src/data.py` (`DOMAIN_SHEET`, discord weight 2.0) |
| Domain token at the start of every example | `src/data.py` / `src/tokenizer.py` |
| Style-morph bridge curriculum | `data/bridges.jsonl` (`{"text", "from", "to"}`), mixed via `--bridge-weight` |
| Multi-teacher distillation | `src/distill.py generate` (persona-prompted teacher API, refusal-filtered) |
| MicroDialectBench (ppl + adversarial purity + blind judge) | `src/eval_bench.py` |
| Plan B: LoRA-per-dialect, classifier-merged at inference | `src/lora.py`, `src/train.py --lora-rank`, `src/predict.py` |
| Meta touch: training journal as fake commits | `src/train.py --journal`, `src/distill.py commits` |
| Chatbot front end | `src/chat.py` |
| Synthetic starter corpus | `src/make_data.py` |
| One-command phase runners | `src/phases.py` |
| Repo commits + issues ingestion | `src/ingest_repo.py` |

## Domain sheet

| Domain | Tag | Teacher persona | Source | Sampling weight |
|---|---|---|---|---|
| shakes | `<shakes>` | reply as if Polonius | Gutenberg plays and sonnets | 1.0 |
| kernel | `<kernel>` | grumpy kernel maintainer | LKML, man pages, kernel logs | 1.0 |
| dadshop | `<dadshop>` | dad mid-woodworking, puns mandatory | dad-joke datasets, workshop manuals | 1.0 |
| discord | `<discord>` | chronically online mod | synthetic ToS-safe slang only | 2.0 |
| commits | `<commits>` | chaotic contributor | public git messages + journal | 1.0 |
| chat | `<chat>` | plain assistant | distilled giant transcripts | 1.0 |
| issues | `<issues>` | helpful coding assistant | GitHub issues and PR discussions | 1.0 |

## Quick start (CPU, ~5 min)

No GPU needed. Install CPU-only PyTorch to avoid the multi-GB CUDA bundle, then run the
one-command demo:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt   # torch is already satisfied; everything else is stdlib
python -m unittest discover -s tests -v
python -m src.phases demo         # synthetic data + tiny train + bench, ~2 min on CPU
```

Demo artifacts land in `outputs/demo/`. On a GPU machine, install the CUDA build matching your
driver from https://download.pytorch.org/whl/ instead.

## Presets

- `tiny`: ~0.2M params — demos and pipeline checks on CPU.
- `medium`: **9.5M params** (2 experts, coding track) to **29M** (7 experts, full mix) — the CPU-friendly capacity jump.
- `small`: ~81M params — GPU-oriented.

## Data format

One JSONL file per domain in `data/`, plus an optional bridge file:

```json
{"text": "hark thou art a fair maiden"}
```
```json
{"text": "hark thou comrade ngl lowkey", "from": "shakes", "to": "discord"}
```

Examples are tagged with their domain token. Training batches tile/truncate to `--seq-len` for
fixed-size sampling; evaluation scores each example at its natural length (truncated only, never
repeated). A held-out slice per domain is used for perplexity tracking.

## Quickstart

```bash
# 1. optional: distill synthetic dialect transcripts from a teacher API
 export ANAX_TEACHER_API_KEY=...   # Mistral API or any OpenAI-compatible endpoint
 python -m src.distill generate --out data --examples 200

# 2. train the shared mixture (tiny preset for smoke tests, small for real runs)
 python -m src.train --data-dir data --out outputs/base --preset small --steps 20000 \
     --seq-len 512 --eval-every 500 --journal outputs/journal.txt

# 3. bench: per-domain perplexity + adversarial bleed-through (+ optional blind judge)
 python -m src.eval_bench --checkpoint outputs/base/final.pt --data-dir data --judge

# 4. chat
 python -m src.chat --checkpoint outputs/base/final.pt --domain shakes

# 5. meta touch: turn the training journal into commit-dialect training data
 python -m src.distill commits --metrics outputs/base/metrics.jsonl --out data/commits.jsonl
```

## Coding-assistant track (real repo data)

Ingest commit history and issues from a GitHub repo (requires an authenticated `gh` CLI), then train
on just those domain files:

```bash
python -m src.ingest_repo --repo M0M052/AnaX --out data_coding --max-commits 200 --max-issues 100
python -m src.phases phase2 --data-dir data_coding --preset tiny --steps 20000 --seq-len 256 --eval-every 1000
```

The ingester writes `commits.jsonl` (commit subjects, merges excluded) and `issues.jsonl` (issue and
pull-request title + body, plus conversation comments). It reads the repo's default branch.
`--max-comment-threads` caps how many threads have comments fetched (each thread is one extra API
call). Use `--append` to combine multiple repos in one data dir; otherwise each run overwrites.
Training uses whichever domain files exist in the data dir, so a coding-only corpus trains a
two-expert model automatically. Each domain keeps at least one held-out example when possible, so
per-domain perplexity is never silently empty on small datasets.

The ingester also writes **instruction pairs** into `issues.jsonl` using `<question>`/`<answer>`
markers (prompt = issue/PR, response = a comment, maintainer comments preferred, up to 3 per
thread). After training, use paired chat mode to get turn-taking replies:

```bash
python -m src.chat --checkpoint outputs/phase2/final.pt --domain issues --paired
```

## Phased execution (Phases 1–5)

```bash
# synthetic starter corpus: 2000 unique examples/domain + 500 bridges by default
# (replace with real tagged data for real runs)
python -m src.make_data --out data

python -m src.phases phase1                                      # transformer + router unit tests
python -m src.phases phase2 --preset small --steps 20000         # baseline + ppl + bleed-through
python -m src.phases phase3 --preset small --steps 20000         # bridges A/B, reports delta bleed-through
python -m src.phases phase4 --preset small                       # teacher ingestion (needs ANAX_TEACHER_API_KEY) + LoRA adapters
python -m src.phases phase5 --checkpoint outputs/phase3/bridges/final.pt --judge
```

Each phase writes checkpoints, metrics, and bench reports under `outputs/phaseN/`; phase 3 writes
`comparison.json` with the bleed-through delta (negative = bridges help). All phases accept
`--data-dir`, `--out-root`, `--steps`, `--seq-len`; the `tiny` preset runs the whole pipeline on CPU
for plumbing checks. Phase 4 skips teacher ingestion when `ANAX_TEACHER_API_KEY` is unset and trains
adapters on the synthetic corpus instead. Training phases also accept `--lr` and
`--early-stop-patience N` (stop when mean val ppl hasn't improved for N evals; best weights are
restored) — useful for small datasets.

### Plan B (LoRA zoo)

```bash
# per-dialect adapters on the frozen shared base
 for d in shakes kernel dadshop discord commits chat; do
   python -m src.train --data-dir data --init-from outputs/base/final.pt \
       --only-domain $d --lora-rank 8 --steps 2000 --out outputs/lora_$d
   cp outputs/lora_$d/lora_adapter.pt outputs/lora/$d.pt
 done

# inference: single adapter, or style-classifier-weighted mixing
 python -m src.predict --base outputs/base/final.pt --lora-dir outputs/lora \
     --domain shakes --prompt "hark thou art"
 python -m src.predict --base outputs/base/final.pt --lora-dir outputs/lora \
     --data-dir data --prompt "ngl this is lowkey fr"
```

## Try → fail → move on gates

1. **Week-1 gate:** `--only-domain shakes` single-expert fine-tune — does it sound on-domain?
2. **Mixture gate:** joint training; the forgetting report flags any domain whose ppl worsens >30%
   (switch to Plan B).
3. **Router gate:** compare `bleed_through_rate` against Plan B; router collapse means more
   adversarial router training or drop to Plan B.
4. **Bridge gate:** train with and without `bridges.jsonl`; the bleed-through delta is the headline number.
5. **Blind giant-test:** `eval_bench --judge` with a pre-registered win-rate threshold.

## Verified smoke results (CPU, synthetic data)

- 22 unit tests pass (`tests/`).
- Parameter counts: tiny preset **~79K–202K**, medium preset **9,513,728** (2 experts) / **29,184,768** (7 experts), small preset **80,908,288** — all under the 100M target.
- End-to-end exercised on CPU: corpus generation, training with per-domain eval, MicroDialectBench,
  LoRA adapter training/save/load, delta mixing, classifier routing, and repo ingestion
  (`src/ingest_repo.py`) against real GitHub repositories.
- The demo (`python -m src.phases demo`) runs the full pipeline in ~10 seconds on CPU.

## Contributing

Contributions are welcome — data, domains, evals, adapters, and docs all count.

- **Run the tests first:** `python -m unittest discover -s tests -v` (CPU, ~2s). Keep them passing.
- **More data:** extend templates in `src/make_data.py`, or ingest real repos with `src/ingest_repo.py`.
- **New domains:** add an entry to `DOMAIN_SHEET` in `src/data.py`, a bank in `src/make_data.py`,
  and a lexicon in `src/eval_bench.py`.
- **Evals:** add adversarial prompts or lexicons in `src/eval_bench.py`; the blind judge needs
  `ANAX_TEACHER_API_KEY`.
- **Data etiquette:** synthetic or publicly available data only — no scraping of services like Discord.
- **PRs:** draft PRs are welcome; keep changes focused and include tests for new behavior.

Questions or ideas? Open an issue.

## Honest limits

- Byte-level tokenizer restricted to printable ASCII (+ newline) as a dependency-free baseline;
  non-ASCII characters become `?` and generation masks all other ids. Swap in BPE for real runs.
- Small synthetic corpora + many training steps cause verbatim memorization (ppl ≈ 1.0);
  scale data diversity before reading too much into the metrics. The generator deduplicates
  examples and defaults to 2000 unique samples per domain for this reason.
- Purity bench uses lexicon hit rates as a heuristic, not a linguistic judge; the `--judge` mode
  needs a real teacher/judge API for the blind impersonation test.
- Router training currently has load-balancing only — the plan's adversarial anti-bleed router
  training is not implemented yet.
- Distillation generates synthetic text only; no Discord scraping (ToS).
- Actual quality ("sounds like a giant") is untested here: it needs real corpora, GPU training,
  and teacher generations.
