import argparse
import json
import math
import subprocess
from pathlib import Path

PER_PAGE = 100


def clean_commit_message(message, min_chars=10, max_chars=280):
    if not message:
        return None
    subject = message.strip().splitlines()[0].strip() if message.strip() else ""
    if not subject or subject.lower().startswith("merge"):
        return None
    if len(subject) < min_chars:
        return None
    return subject[:max_chars]


def issue_to_text(title, body, min_chars=10, max_chars=500):
    title = (title or "").strip()
    body = (body or "").strip()
    if not title and not body:
        return None
    text = title + ("\n\n" + body if body else "")
    if len(text) < min_chars:
        return None
    return text[:max_chars]


def gh_jsonl(endpoint, jq):
    result = subprocess.run(
        ["gh", "api", endpoint, "--jq", jq],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(f"gh api failed for {endpoint}:\n{result.stderr.strip()}")
    rows = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def fetch_all(repo, kind, max_items):
    if kind == "commits":
        jq = ".[] | {text: .commit.message}"
    else:
        jq = ".[] | select(.pull_request == null) | {title: .title, body: .body}"
    rows = []
    max_pages = math.ceil(max_items / PER_PAGE)
    for page in range(1, max_pages + 1):
        if kind == "commits":
            endpoint = f"repos/{repo}/commits?per_page={PER_PAGE}&page={page}"
        else:
            endpoint = f"repos/{repo}/issues?state=all&per_page={PER_PAGE}&page={page}"
        page_rows = gh_jsonl(endpoint, jq)
        if not page_rows:
            break
        rows.extend(page_rows)
        if len(page_rows) < PER_PAGE:
            break
    return rows[:max_items]


def dedupe(texts):
    return list(dict.fromkeys(texts))


def write_examples(path, texts, append=False):
    mode = "a" if append else "w"
    with open(path, mode, encoding="utf-8") as f:
        for text in texts:
            f.write(json.dumps({"text": text}) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Ingest GitHub repo commits and issues into training JSONL.")
    parser.add_argument("--repo", required=True, help="owner/repo on GitHub (requires authenticated gh CLI)")
    parser.add_argument("--out", default="data_coding")
    parser.add_argument("--max-commits", type=int, default=200)
    parser.add_argument("--max-issues", type=int, default=100)
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()
    if "/" not in args.repo:
        raise SystemExit("--repo must be owner/repo")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    commit_rows = fetch_all(args.repo, "commits", args.max_commits)
    commit_texts = dedupe([t for t in (clean_commit_message(r.get("text")) for r in commit_rows) if t])
    if commit_texts:
        write_examples(out / "commits.jsonl", commit_texts, args.append)
    print(f"commits: {len(commit_texts)} examples -> {out / 'commits.jsonl'}")

    issue_rows = fetch_all(args.repo, "issues", args.max_issues)
    issue_texts = dedupe([t for t in (issue_to_text(r.get("title"), r.get("body")) for r in issue_rows) if t])
    if issue_texts:
        write_examples(out / "issues.jsonl", issue_texts, args.append)
        print(f"issues: {len(issue_texts)} examples -> {out / 'issues.jsonl'}")
    else:
        print("issues: none found (skipped)")


if __name__ == "__main__":
    main()
