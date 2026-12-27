import argparse
import json
import random
from pathlib import Path

from src.data import DOMAINS

BANKS = {
    "shakes": {
        "noun": ["maiden", "prince", "ghost", "crown", "letter", "king", "queen", "dagger", "castle", "prophecy", "soldier", "banquet", "tower", "sea", "fortune", "ring", "throne", "lute", "gloom", "honour"],
        "adj": ["fair", "grim", "noble", "treacherous", "loyal", "cruel", "gentle", "proud", "weary", "bright", "hollow", "ancient", "restless", "faithful", "doomed", "merry", "sombre", "valiant", "quiet", "wistful"],
        "verb": ["doth wander", "hath spoken", "doth fear", "hath sworn", "doth await", "hath forgotten", "doth pursue", "hath betrayed"],
        "thou_verb": ["wanderest", "fearest", "speakest", "awaitest", "seekest", "loveth"],
        "place": ["castle", "forest", "court", "sea", "abbey", "market", "tower", "garden"],
        "frames": [
            "Hark! {noun} art {adj}.",
            "Prithee, {noun} {verb} hence.",
            "Forsooth, the {noun} is {adj}.",
            "Thou {thou_verb} like a {adj} {noun}.",
            "Alas, the {adj} {noun} hath fallen.",
            "I say unto thee: the {noun} {verb} not.",
            "In yonder {place}, a {adj} {noun} doth wait.",
            "Good sir, the {noun} beareth {adj} tidings.",
            "Beware the {adj} {noun} in yonder {place}.",
            "Prithee stay, {noun}, thou art {adj} indeed.",
            "The {place} echoeth with {adj} sounds.",
            "Lo, the {noun} {verb} like a {adj} dream.",
            "Good faith, a {adj} {noun} approacheth.",
            "Thus spake the {noun} of yonder {place}.",
            "What {adj} tidings hath the {noun} brought?",
            "Sing thou of the {adj} {noun} and the {place}.",
        ],
    },
    "kernel": {
        "noun": ["patch", "driver", "module", "syscall", "buffer", "socket", "thread", "mutex", "inode", "page", "stack", "heap", "irq", "dma", "firmware", "scheduler", "cache", "lock", "descriptor", "vmalloc"],
        "err": ["kernel panic", "segfault", "regression", "null deref", "use-after-free", "deadlock", "memory leak", "off-by-one", "race condition", "stack overflow"],
        "tool": ["git", "make", "gcc", "gdb", "strace", "ftrace", "kprobe", "perf"],
        "frames": [
            "The {noun} causes a {err}.",
            "Revert the {noun}; it introduced a {err}.",
            "LKML: NAK on the {noun}.",
            "Fix the {err} in {noun} before merge.",
            "{tool} says the {noun} is broken.",
            "Run {tool} on the {noun} and report the {err}.",
            "The {noun} still shows a {err} after boot.",
            "NAK on {noun}: breaks boot with a {err}.",
            "I ran {tool}; the {noun} triggers a {err}.",
            "Patch {noun} to avoid the {err}.",
            "Who reviewed the {noun}? It causes a {err}.",
            "The {noun} is not ready; see the {err} log.",
            "Reproduce with {tool}: {noun} plus {err}.",
            "Upstream NAK on the {noun} due to a {err}.",
        ],
    },
    "dadshop": {
        "tool": ["saw", "plane", "chisel", "mallet", "drill", "sander", "hammer", "tape measure"],
        "verb": ["cut", "sanded", "nailed", "planed", "drilled", "hammered", "measured", "glued"],
        "frames": [
            "I grabbed my {tool} and {verb} it today.",
            "Measure twice, {verb} once with the {tool}.",
            "That {tool} pun was pure sawdust.",
            "Dad joke incoming: my {tool} is feeling sharp.",
            "I {verb} the shelf and now it is level. Mostly.",
            "Why did the {tool} go to school? To get a little sharper.",
            "My {tool} and I have a pun-derful relationship.",
            "Careful with the {tool}, I only {verb} once.",
            "The workshop smells like {tool} and bad puns.",
            "I {verb} my fingers too. Dad problems.",
            "This project is sawdust and determination.",
            "Dad tip: always {verb} with the {tool} facing away.",
            "My {tool} is hand-y around the house.",
            "I made a {tool} pun so bad it needed sanding.",
        ],
    },
    "discord": {
        "clause": ["this bug is broken", "the deploy is on fire", "my code works on my machine", "the meeting could have been an email", "wifi is garbage again", "this update broke everything", "the server is down", "my code is lowkey haunted", "the tests are failing", "the demo went great", "the code review took forever", "the bug is in prod", "the new feature is unnecessary", "the docs are wrong", "the deploy took all night", "the frontend is a mess", "the backend is solid", "the standup was short", "the cache is stale", "the build is green", "the pr is tiny", "the bug only happens on fridays", "the code is spaghetti", "the release went smoothly"],
        "frames": [
            "ngl {clause}, fr",
            "{clause} no cap",
            "lowkey {clause}",
            "{clause}, based ratio",
            "fr {clause}",
            "bro {clause}",
            "{clause} and i am not okay",
            "ngl fr {clause}",
            "lowkey based because {clause}",
            "{clause}, actually",
            "no cap {clause}",
            "i am lowkey stressed because {clause}",
            "{clause} tbh",
        ],
    },
    "commits": {
        "change": ["the lint error", "the rebase conflict", "the merge conflict", "the flaky test", "the null check", "the off-by-one error", "the race condition", "the memory leak", "the failing migration", "the typo in the docs", "the unused import", "the slow query", "the broken link", "the outdated dependency", "the duplicate code", "the missing test", "the wrong constant", "the css overflow", "the timezone bug", "the cache invalidation"],
        "area": ["parser", "router", "auth", "cache", "docs", "tests", "build", "api"],
        "frames": [
            "fix: {change}",
            "refactor: {change}",
            "revert: {change} caused a regression",
            "review: {change} needs another pass",
            "fix({area}): {change}",
            "refactor({area}): simplify {change}",
            "test({area}): cover {change}",
            "docs({area}): explain {change}",
            "chore: bump deps after {change}",
            "fix: {change} (follow-up)",
            "refactor({area}): remove {change}",
            "test({area}): reproduce {change}",
            "fix: {change}, again",
            "style({area}): lint after {change}",
        ],
    },
    "chat": {
        "do": ["help with that", "summarize the doc", "draft the email", "explain the concept", "write the summary", "debug the error", "plan the trip", "translate the text", "outline the essay", "review the code", "summarize the meeting", "draft the report"],
        "frames": [
            "Sure, here is what I can do to help you.",
            "I can {do}, but I cannot share private data.",
            "Happy to {do} — want me to start?",
            "Here is a clear answer to your question.",
            "I can {do} and explain each step.",
            "Sure — I can {do} if you share the details.",
            "Allow me to {do}.",
            "I would be glad to {do}.",
            "Here is what I can do: {do}.",
            "I can {do}, step by step.",
            "Of course, I can {do}.",
            "I am happy to {do} today.",
            "Sure thing — I can {do} right now.",
            "I can {do}, and I will keep it clear and concise.",
        ],
    },
    "issues": {
        "topic": ["parser", "authentication", "the cache", "the build", "the docs", "the test suite", "the api", "the ui"],
        "goal": ["fix a bug", "add a feature", "improve performance", "update the docs", "write tests", "refactor the code"],
        "frames": [
            "Bug: {topic} fails unexpectedly.",
            "How do I {goal}?",
            "Feature request: {goal} would help.",
            "Docs unclear about {topic}.",
            "The {topic} broke after the latest update.",
            "Question: can I {goal}?",
            "Issue: intermittent failure in {topic}.",
            "Please {goal} — it is blocking my work.",
            "The {topic} docs are missing examples.",
            "Bug report: {topic} returns wrong results.",
            "Enhancement: {goal} would reduce boilerplate.",
            "Steps to reproduce: {topic} then {goal} fails.",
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
    ("commits", "issues"),
    ("kernel", "issues"),
]


def fill_frame(domain, rng):
    bank = BANKS[domain]
    frame = rng.choice(bank["frames"])
    slots = {key: rng.choice(values) for key, values in bank.items() if key != "frames"}
    return frame.format(**slots)


def sample_text(domain, rng):
    text = fill_frame(domain, rng)
    if rng.random() < 0.35:
        text += " " + fill_frame(domain, rng)
    return text


def unique_samples(domain, n, rng):
    texts, seen = [], set()
    attempts = 0
    while len(texts) < n and attempts < n * 50:
        text = sample_text(domain, rng)
        attempts += 1
        if text not in seen:
            seen.add(text)
            texts.append(text)
    return texts


def bridge_samples(n, rng):
    rows, seen = [], set()
    attempts = 0
    while len(rows) < n and attempts < n * 50:
        source, target = BRIDGE_PAIRS[attempts % len(BRIDGE_PAIRS)]
        text = f"{sample_text(source, rng)} {sample_text(target, rng)}"
        attempts += 1
        if text not in seen:
            seen.add(text)
            rows.append((source, target, text))
    return rows


def generate(out_dir, n, n_bridges, seed):
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for domain in DOMAINS:
        texts = unique_samples(domain, n, rng)
        path = out_dir / f"{domain}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for text in texts:
                f.write(json.dumps({"text": text}) + "\n")
        print(f"{domain}: {len(texts)} unique examples -> {path}")
    rows = bridge_samples(n_bridges, rng)
    bridge_path = out_dir / "bridges.jsonl"
    with open(bridge_path, "w", encoding="utf-8") as f:
        for source, target, text in rows:
            f.write(json.dumps({"text": text, "from": source, "to": target}) + "\n")
    print(f"bridges: {len(rows)} unique code-switched examples -> {bridge_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic starter corpus for all dialects.")
    parser.add_argument("--out", default="data")
    parser.add_argument("--n", type=int, default=2000, help="unique examples per domain")
    parser.add_argument("--bridges", type=int, default=500, help="style-morph bridge examples")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate(args.out, args.n, args.bridges, args.seed)


if __name__ == "__main__":
    main()
