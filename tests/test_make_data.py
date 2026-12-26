import json
import tempfile
import unittest
from pathlib import Path

from src.data import DOMAINS, load_dataset
from src.make_data import generate


class TestMakeData(unittest.TestCase):
    def test_generates_loadable_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            generate(tmp, n=20, n_bridges=6, seed=0)
            for domain in DOMAINS:
                path = Path(tmp) / f"{domain}.jsonl"
                self.assertTrue(path.exists())
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                self.assertEqual(len(rows), 20)
                self.assertTrue(all(row["text"] for row in rows))
                self.assertGreater(len({row["text"] for row in rows}), 5)
            pools, _ = load_dataset(tmp, domains=DOMAINS, seed=0)
            self.assertTrue(all(pools[d] for d in DOMAINS))
            bridges = [e for pool in pools.values() for e, _ in pool if e.bridge_from]
            self.assertEqual(len(bridges), 6)

    def test_unique_examples_at_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            generate(tmp, n=200, n_bridges=20, seed=0)
            for domain in DOMAINS:
                rows = [json.loads(line) for line in (Path(tmp) / f"{domain}.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 200)
                self.assertEqual(len({row["text"] for row in rows}), 200)

    def test_seed_reproducibility(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            generate(a, n=10, n_bridges=2, seed=42)
            generate(b, n=10, n_bridges=2, seed=42)
            for domain in DOMAINS:
                self.assertEqual(
                    (Path(a) / f"{domain}.jsonl").read_text(),
                    (Path(b) / f"{domain}.jsonl").read_text(),
                )


if __name__ == "__main__":
    unittest.main()
