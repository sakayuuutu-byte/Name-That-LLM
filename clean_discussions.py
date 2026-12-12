"""Shrink a discussions .txt made by fetch_discussions.py down to the useful content.

Usage:
    python clean_discussions.py <input.txt> [-o output.txt]

What it removes:
  * off-topic topics (prizes/eligibility, team recruiting, submission queue/help requests, ...)
  * low-value comments ("thanks for sharing", "great work", "+1", very short replies)
  * images, bold markers, non-useful link URLs, HTML entities, separators, empty lines, unknown authors,
    timestamps and per-topic URLs (the topic id is kept)
  * code blocks longer than --max-code-lines are truncated

This file is ASCII-only on purpose, so it runs whatever encoding it is saved in.
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

TOPIC_HEADER = re.compile(r"^Topic #(\d+): (.*)$")
META = re.compile(r"^Author: (.*?)\s+Posted: (\S+)")
VOTES = re.compile(r"^Votes: (-?\d+)\s+Comments: (\d+)")
MESSAGE = re.compile(r"^( *)\[(.*?)\] (\d{4}-\d{2}-\d{2})[^(]*\(\+?(-?\d+)\)\s*$")

# Topics whose title matches are administrative / off-topic for modelling.
OFF_TOPIC = re.compile(
    r"under-18|prize|eligibility|payment|team ?up|teammate|looking to merge|recruitment|"
    r"queu|cancel or withdraw|how much time it take|how to get started|i want to help|"
    r"i need help|problem in submission|what exactly one have to do|serious queries|"
    r"^api request$|what's the difference|reminds me of|^gpu compute|request access",
    re.IGNORECASE,
)

# Comments that carry no information.
LOW_VALUE = re.compile(
    r"^(thanks?|thank you|thx|great|nice|good|awesome|amazing|cool|congrat|interesting|"
    r"helpful|useful|wow|following|upvoted|\+1|same here|me too|well done|good job|"
    r"excellent|insightful|love (this|it)|hello|hi\b|hey\b)",
    re.IGNORECASE,
)
MIN_COMMENT_CHARS = 60

KEEP_LINK_HOSTS = re.compile(r"kaggle\.com/(datasets|code|models|competitions)|github\.com|huggingface\.co|arxiv\.org")


def clean_text(text: str) -> str:
    text = html.unescape(text).replace("\xa0", " ")
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)  # images
    # [label](url): keep url only for datasets / code / papers, else keep just the label
    text = re.sub(
        r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
        lambda m: f"{m.group(1)} ({m.group(2)})" if KEEP_LINK_HOSTS.search(m.group(2)) else m.group(1),
        text,
    )
    text = text.replace("**", "")  # bold markers add nothing for reading
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*(-{3,}|\*{3,}|_{3,})\s*$", "", text, flags=re.MULTILINE)  # horizontal rules
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate_code(text: str, max_lines: int) -> str:
    def repl(m: re.Match) -> str:
        lines = m.group(0).split("\n")
        if len(lines) - 2 <= max_lines:
            return m.group(0)
        kept = lines[: max_lines + 1]
        return "\n".join(kept + [f"# ... ({len(lines) - 2 - max_lines} lines omitted)", "```"])

    return re.sub(r"```.*?```", repl, text, flags=re.DOTALL)


def is_low_value(body: str, votes: int) -> bool:
    plain = re.sub(r"[@#*_`>]", "", body).strip()
    if not plain:
        return True
    if votes >= 3:
        return False
    if len(plain) < MIN_COMMENT_CHARS:
        return True
    return bool(LOW_VALUE.match(plain)) and len(plain) < 150


def parse(path: Path):
    """Yield topics as dicts: id, title, date, votes, comments, messages[(depth, votes, body)]."""
    lines = path.read_text(encoding="utf-8").splitlines()
    topics, cur, msg = [], None, None

    def flush_msg():
        nonlocal msg
        if cur is not None and msg is not None:
            depth, votes, body = msg
            cur["messages"].append((depth, votes, "\n".join(body)))
        msg = None

    for line in lines:
        m = TOPIC_HEADER.match(line)
        if m:
            flush_msg()
            cur = {"id": m.group(1), "title": m.group(2).strip(), "date": "", "votes": 0, "comments": 0, "messages": []}
            topics.append(cur)
            continue
        if cur is None or line.startswith("====") or line.startswith("URL: "):
            continue
        if not cur["messages"] and msg is None:
            if m := META.match(line):
                cur["date"] = m.group(2)
                continue
            if m := VOTES.match(line):
                cur["votes"], cur["comments"] = int(m.group(1)), int(m.group(2))
                continue
        m = MESSAGE.match(line)
        if m:
            flush_msg()
            depth = len(m.group(1)) // 4
            msg = (depth, int(m.group(4)), [])
            continue
        if msg is not None:
            prefix = " " * (msg[0] * 4 + 2)
            msg[2].append(line[len(prefix):] if line.startswith(prefix) else line.strip())
    flush_msg()
    return topics


def render(topics, max_code_lines: int):
    out, dropped_topics, dropped_comments, kept = [], [], 0, 0
    for t in topics:
        if OFF_TOPIC.search(t["title"]):
            dropped_topics.append(t)
            continue
        parts = []
        skip_below = None  # drop replies under a dropped comment only if they are low value too
        for i, (depth, votes, body) in enumerate(t["messages"]):
            body = truncate_code(clean_text(body), max_code_lines)
            first = i == 0
            if not first and is_low_value(body, votes):
                dropped_comments += 1
                continue
            indent = "  " * depth
            vote_tag = f"[+{votes}] " if votes > 0 else ""
            label = "" if first else f"{indent}- {vote_tag}"
            body_lines = body.splitlines() or [""]
            if first:
                parts.append("\n".join(body_lines))
            else:
                pad = indent + "  "
                parts.append(label + body_lines[0] + "".join("\n" + pad + b if b else "\n" for b in body_lines[1:]))
        if not parts or not parts[0].strip():
            dropped_topics.append(t)
            continue
        kept += 1
        header = f"## #{t['id']} {t['title']}  (votes {t['votes']}, comments {t['comments']}, {t['date']})"
        body = parts[0]
        comments = "\n".join(parts[1:])
        out.append(header + "\n" + body + ("\n\nComments:\n" + comments if comments else ""))
    return out, dropped_topics, dropped_comments, kept


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=None)
    ap.add_argument("--max-code-lines", type=int, default=40)
    args = ap.parse_args(argv)

    topics = parse(args.input)
    sections, dropped, dropped_comments, kept = render(topics, args.max_code_lines)
    first = args.input.read_text(encoding="utf-8").splitlines()[:2]
    head = [l for l in first if l.startswith(("Competition:", "Fetched:"))]
    head.append(f"Topics kept: {kept} / {len(topics)}  (comments removed as low-value: {dropped_comments})")
    if dropped:
        head.append("Topics removed (off-topic or empty): " + "; ".join(f"#{t['id']} {t['title']}" for t in dropped))

    output = args.output or args.input.with_name(args.input.stem + "_clean.txt")
    output.write_text("\n".join(head) + "\n\n" + "\n\n".join(sections) + "\n", encoding="utf-8")
    before, after = args.input.stat().st_size, output.stat().st_size
    print(f"Saved: {output}  ({before:,} -> {after:,} bytes, {after / before:.0%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
