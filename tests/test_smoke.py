import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from src.data import DOMAINS, TAGS, Example, MixtureSampler, encode_examples, load_dataset
from src.distill import filter_examples, metrics_to_commits
from src.eval_bench import detect_domains, purity_report
from src.lora import (
    HashingStyleClassifier,
    LoRALinear,
    apply_delta,
    apply_lora,
    collect_deltas,
    mix_adapter_deltas,
    save_lora_adapter,
)
from src.model import PRESETS, PersonaMoE, config_from_preset
from src.tokenizer import ByteTokenizer
from src.train import SPECIALS, EarlyStopper, perplexity_for_rows


def make_tiny_model():
    torch.manual_seed(0)
    tokenizer = ByteTokenizer(SPECIALS)
    config = config_from_preset("tiny", tokenizer.vocab_size)
    return PersonaMoE(config), tokenizer


def write_dataset(root, domains=("shakes", "discord"), n=40):
    root = Path(root)
    texts = {
        "shakes": "thou art a fair maiden hark! prithee stay",
        "discord": "ngl this is lowkey broken fr no cap",
        "kernel": "the patch causes a kernel panic fix the regression",
        "dadshop": "measure twice cut once dad joke about sawdust",
        "commits": "fix the lint error rebase and merge conflict",
        "chat": "sure here is what I can do to help you today",
    }
    for domain in domains:
        with open(root / f"{domain}.jsonl", "w", encoding="utf-8") as f:
            for _ in range(n):
                f.write(json.dumps({"text": texts[domain]}) + "\n")
    with open(root / "bridges.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"text": "hark thou comradeng lowkey", "from": "shakes", "to": "discord"}) + "\n")


class TestModel(unittest.TestCase):
    def test_forward_backward(self):
        model, tokenizer = make_tiny_model()
        ids = torch.tensor([tokenizer.encode("hello world", domain_tag="<chat>")] * 4)
        logits, aux = model(ids[:, :-1])
        self.assertEqual(logits.shape, (4, ids.shape[1] - 1, tokenizer.vocab_size))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertGreater(aux.item(), 0)
        loss = logits.sum() + aux
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)

    def test_generate(self):
        model, tokenizer = make_tiny_model()
        ids = torch.tensor([tokenizer.encode("hello", add_eos=False)])
        out = model.generate(ids, max_new_tokens=5)
        self.assertEqual(out.shape[1], ids.shape[1] + 5)

    def test_seq_len_beyond_rope_cache(self):
        model, tokenizer = make_tiny_model()
        ids = torch.randint(0, tokenizer.vocab_size, (2, 300))
        logits, _ = model(ids)
        self.assertEqual(logits.shape[1], 300)
        self.assertTrue(torch.isfinite(logits).all())

    def test_medium_preset_cpu_sized(self):
        config = config_from_preset("medium", 266)
        config.n_experts = 2
        params = PersonaMoE(config).num_params()
        self.assertGreater(params, 5_000_000)
        self.assertLess(params, 20_000_000)
        print(f"\nmedium preset (2 experts) params: {params:,}")
        config.n_experts = 7
        self.assertLess(PersonaMoE(config).num_params(), 100_000_000)

    def test_small_preset_under_100m(self):
        config = config_from_preset("small", 263)
        params = PersonaMoE(config).num_params()
        self.assertLess(params, 100_000_000)
        self.assertGreater(params, 1_000_000)
        print(f"\nsmall preset params: {params:,}")


class TestEarlyStop(unittest.TestCase):
    def test_early_stopper(self):
        model, _ = make_tiny_model()
        es = EarlyStopper(patience=2)
        self.assertFalse(es.update(10.0, model))
        self.assertFalse(es.update(9.0, model))
        self.assertFalse(es.update(9.5, model))
        self.assertTrue(es.update(9.6, model))
        es.restore(model)
        disabled = EarlyStopper(patience=0)
        self.assertFalse(disabled.update(1.0, model))
        self.assertFalse(disabled.update(2.0, model))
        self.assertFalse(disabled.update(None, model))


class TestTokenizer(unittest.TestCase):
    def test_decode_skips_special_tokens(self):
        tokenizer = ByteTokenizer(SPECIALS)
        ids = tokenizer.encode("hello", domain_tag="<chat>")
        self.assertEqual(tokenizer.decode(ids), "hello")
        self.assertIn("<chat>", tokenizer.decode(ids, skip_special=False))

    def test_generate_stop_id(self):
        model, tokenizer = make_tiny_model()
        ids = torch.tensor([tokenizer.encode("hello", add_eos=False)])
        out = model.generate(ids, max_new_tokens=5, stop_id=tokenizer.eos_id)
        self.assertLessEqual(out.shape[1], ids.shape[1] + 5)

    def test_encode_maps_non_ascii_to_question_mark(self):
        tokenizer = ByteTokenizer(SPECIALS)
        ids = tokenizer.encode("héllo—world\n", add_eos=False)
        self.assertTrue(all(i < 128 for i in ids))
        self.assertIn(63, ids)
        self.assertIn(10, ids)

    def test_eval_bench_uses_shared_specials(self):
        from src import eval_bench
        self.assertEqual(eval_bench.SPECIALS, SPECIALS)

    def test_encode_parses_special_tokens_in_text(self):
        tokenizer = ByteTokenizer(SPECIALS)
        ids = tokenizer.encode("<question> hi <answer> there", add_eos=False)
        self.assertEqual(ids[0], tokenizer.special_to_id["<question>"])
        self.assertIn(tokenizer.special_to_id["<answer>"], ids)
        self.assertIn(ord("h"), ids)
        self.assertIn(ord("t"), ids)

    def test_generate_respects_allowed_ids(self):
        model, tokenizer = make_tiny_model()
        ids = torch.tensor([tokenizer.encode("hello", add_eos=False)])
        out = model.generate(ids, max_new_tokens=10, allowed_ids=tokenizer.generation_ids)
        generated = out[0].tolist()[ids.shape[1]:]
        self.assertTrue(generated)
        self.assertTrue(all(i in tokenizer.generation_ids for i in generated))


class TestData(unittest.TestCase):
    def test_pipeline_with_bridges(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_dataset(tmp)
            pools, val = load_dataset(tmp, val_fraction=0.1, bridge_weight=0.5, domains=["shakes", "discord"], seed=0)
            self.assertEqual(set(pools), {"shakes", "discord"})
            self.assertEqual(len(val["shakes"]), 4)
            bridge_examples = [e for e, w in pools["discord"] if e.bridge_from == "shakes"]
            self.assertEqual(len(bridge_examples), 1)
            tokenizer = ByteTokenizer(SPECIALS)
            sampler = MixtureSampler(pools, tokenizer, seq_len=32, seed=0)
            batch, domains = sampler.sample_batch(16)
            self.assertEqual(batch.shape, (16, 32))
            self.assertEqual(len(domains), 16)
            first_ids = batch[:, 0].tolist()
            tag_ids = {tokenizer.special_to_id[TAGS[d]] for d in DOMAINS}
            self.assertTrue(all(i in tag_ids for i in first_ids))

    def test_eval_examples_use_natural_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_dataset(tmp, domains=("shakes",), n=10)
            _, val = load_dataset(tmp, domains=["shakes"], val_fraction=0.2, seed=0)
            tokenizer = ByteTokenizer(SPECIALS)
            rows = encode_examples(val["shakes"], tokenizer, seq_len=256)
            self.assertTrue(rows)
            self.assertTrue(all(len(r) < 256 for r in rows))

    def test_val_split_guarantees_held_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_dataset(tmp, domains=("shakes",), n=3)
            pools, val = load_dataset(tmp, domains=["shakes"], val_fraction=0.05, seed=0)
            self.assertEqual(len(val["shakes"]), 1)
            self.assertEqual(len(pools["shakes"]), 2)

    def test_perplexity_for_rows(self):
        model, tokenizer = make_tiny_model()
        rows = [tokenizer.encode("hello there", domain_tag="<chat>")]
        ppl = perplexity_for_rows(model, rows)
        self.assertTrue(math.isfinite(ppl))
        self.assertGreater(ppl, 1.0)


class TestLoRA(unittest.TestCase):
    def test_merge_and_mix(self):
        model, _ = make_tiny_model()
        apply_lora(model, rank=4)
        lora_modules = [m for m in model.modules() if isinstance(m, LoRALinear)]
        self.assertTrue(lora_modules)
        for m in lora_modules:
            torch.nn.init.normal_(m.lora_B, std=0.05)
        base_weight = model.blocks[0].attn.q_proj.base.weight.detach().clone()
        deltas_a = collect_deltas(model)
        apply_delta(model, deltas_a)
        self.assertFalse(torch.equal(base_weight, model.blocks[0].attn.q_proj.base.weight))

        model2, _ = make_tiny_model()
        apply_lora(model2, rank=4)
        for m in model2.modules():
            if isinstance(m, LoRALinear):
                torch.nn.init.normal_(m.lora_B, std=0.05)
        deltas_b = collect_deltas(model2)
        mixed = mix_adapter_deltas([deltas_a, deltas_b], [0.25, 0.75])
        self.assertEqual(set(mixed), set(deltas_a))
        for name in mixed:
            expected = 0.25 * deltas_a[name] + 0.75 * deltas_b[name]
            self.assertTrue(torch.allclose(mixed[name], expected))

    def test_adapter_roundtrip(self):
        model, _ = make_tiny_model()
        apply_lora(model, rank=4)
        for m in model.modules():
            if isinstance(m, LoRALinear):
                torch.nn.init.normal_(m.lora_B, std=0.05)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shakes.pt"
            save_lora_adapter(model, path)
            sd = torch.load(path, map_location="cpu")
            self.assertEqual(sd["rank"], 4)
            model2, _ = make_tiny_model()
            apply_lora(model2, rank=4)
            model2.load_state_dict(sd["lora"], strict=False)
            for name, module in model2.named_modules():
                if isinstance(module, LoRALinear):
                    original = dict(model.named_modules())[name]
                    self.assertTrue(torch.equal(module.lora_B, original.lora_B))

    def test_classifier(self):
        examples = (
            [Example(text="thou art hark prithee forsooth", domain="shakes") for _ in range(10)]
            + [Example(text="ngl lowkey fr no cap based", domain="discord") for _ in range(10)]
        )
        clf = HashingStyleClassifier(["shakes", "discord"], steps=500)
        clf.fit(examples)
        probs = clf.predict_proba("prithee hark thou")
        self.assertEqual(max(probs, key=probs.get), "shakes")
        probs = clf.predict_proba("ngl no cap fr")
        self.assertEqual(max(probs, key=probs.get), "discord")


class TestEvalAndDistill(unittest.TestCase):
    def test_purity_lexicon(self):
        counts = detect_domains("thou art coming hark")
        self.assertGreater(counts["shakes"], 0)
        counts = detect_domains("ngl fr no cap")
        self.assertGreater(counts["discord"], 0)
        report = purity_report([{"prompt": "p", "expect": "shakes", "forbid": ["discord"], "text": "ngl fr"}])
        self.assertEqual(report["bleed_through_rate"], 1.0)

    def test_distill_filter(self):
        lines = ["Hark! Thou art fair.", "I can't help with that", "x", "A" * 300, "Forsooth, good sir."]
        kept = filter_examples(lines)
        self.assertEqual(kept, ["Hark! Thou art fair.", "Forsooth, good sir."])

    def test_metrics_to_commits(self):
        with tempfile.TemporaryDirectory() as tmp:
            metrics = Path(tmp) / "metrics.jsonl"
            metrics.write_text(json.dumps({"step": 5, "loss": 2.0, "ppl": {"shakes": 10.0}}) + "\n")
            out = Path(tmp) / "commits.jsonl"
            metrics_to_commits(metrics, out)
            rows = [json.loads(l) for l in out.read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["domain"], "commits")
            self.assertIn("fix(persona): step 5", rows[0]["text"])


if __name__ == "__main__":
    unittest.main()
