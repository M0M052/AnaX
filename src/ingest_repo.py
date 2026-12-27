import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

PER_PAGE = 100
MAINTAINER_ASSOC = {"MEMBER", "OWNER", "COLLABORATOR"}


def thread_to_pairs(thread, comments, max_pairs=3):
    prompt = issue_to_text(thread.get("title"), thread.get("body"))
    if not prompt:
        return []
    ranked = sorted(comments, key=lambda c: c.get("association") not in MAINTAINER_ASSOC)
    pairs = []
    for c in ranked:
        response = issue_to_text("", c.get("body"))
        if not response:
            continue
        pairs.append({"prompt": prompt, "response": response})
        if len(pairs) >= max_pairs:
            break
    return pairs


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
    if title and body:
        text = title + "\n\n" + body
    else:
        text = title or body
    if len(text) < min_chars:
        return None
    return text[:max_chars]


def dedupe(texts):
    return list(dict.fromkeys(texts))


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


def fetch_paginated(endpoint_base, jq, max_items, extra_query=""):
    rows = []
    max_pages = math.ceil(max_items / PER_PAGE)
    for page in range(1, max_pages + 1):
        endpoint = f"{endpoint_base}?per_page={PER_PAGE}&page={page}{extra_query}"
        page_rows = gh_jsonl(endpoint, jq)
        if not page_rows:
            break
        rows.extend(page_rows)
        if len(page_rows) < PER_PAGE:
            break
    return rows[:max_items]


def write_examples(path, texts, append=False):
    mode = "a" if append else "w"
    with open(path, mode, encoding="utf-8") as f:
        for text in texts:
            f.write(json.dumps({"text": text}) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Ingest GitHub repo commits, issues, PRs and comments into training JSONL.")
    parser.add_argument("--repo", required=True, help="owner/repo on GitHub (requires authenticated gh CLI)")
    parser.add_argument("--out", default="data_coding")
    parser.add_argument("--max-commits", type=int, default=200)
    parser.add_argument("--max-issues", type=int, default=100, help="issues + PRs to read")
    parser.add_argument("--max-comment-threads", type=int, default=50, help="cap on threads whose comments are fetched")
    parser.add_argument("--append", action="store_true", help="append to existing files instead of overwriting")
    args = parser.parse_args()
    if "/" not in args.repo:
        raise SystemExit("--repo must be owner/repo")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    commit_rows = fetch_paginated(
        f"repos/{args.repo}/commits", ".[] | {text: .commit.message}", args.max_commits
    )
    commit_texts = dedupe([t for t in (clean_commit_message(r.get("text")) for r in commit_rows) if t])
    if commit_texts:
        write_examples(out / "commits.jsonl", commit_texts, args.append)
    print(f"commits: {len(commit_texts)} examples -> {out / 'commits.jsonl'}")

    threads = fetch_paginated(
        f"repos/{args.repo}/issues",
        ".[] | {number: .number, title: .title, body: .body, comments: .comments}",
        args.max_issues,
        extra_query="&state=all",
    )
    texts = [t for t in (issue_to_text(r.get("title"), r.get("body")) for r in threads) if t]
    pairs = []
    n_threads = 0
    n_comments = 0
    for r in threads:
        if not r.get("comments"):
            continue
        if n_threads >= args.max_comment_threads:
            break
        n_threads += 1
        try:
            comments = fetch_paginated(
                f"repos/{args.repo}/issues/{r['number']}/comments",
                ".[] | {body: .body, association: .author_association}",
                PER_PAGE,
            )
        except SystemExit as e:
            print(f"warning: could not fetch comments for #{r['number']}: {e}", file=sys.stderr)
            break
        pairs.extend(thread_to_pairs(r, comments))
        for c in comments:
            t = issue_to_text("", c.get("body"))
            if t:
                texts.append(t)
                n_comments += 1
    pair_texts = [f"<question> {p['prompt']} <answer> {p['response']}" for p in pairs]
    texts.extend(pair_texts)
    texts = dedupe(texts)
    if texts:
        write_examples(out / "issues.jsonl", texts, args.append)
    print(
        f"issues+PRs+comments+pairs: {len(texts)} examples "
        f"({n_comments} comments, {len(pairs)} instruction pairs from {n_threads} threads) -> {out / 'issues.jsonl'}"
    )


if __name__ == "__main__":
    main()
