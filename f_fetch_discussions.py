"""Fetch only the latest N discussions of a Kaggle competition and save them as a .txt on the Desktop.

Requirements (Python 3.11+):
    pip install --upgrade kaggle six    # Kaggle CLI 2.2.0 or later
    kaggle auth login                   # or KAGGLE_API_TOKEN / ~/.kaggle/access_token

Usage:
    python f_fetch_discussions.py <competition> <N>                 # N newest topics (by post date)
    python f_fetch_discussions.py <competition> <N> --by activity   # N most recently commented topics
    python f_fetch_discussions.py <competition> <N> --split         # one file per topic

<competition> is the last part of the competition URL
(e.g. https://www.kaggle.com/competitions/titanic -> titanic).

This file is ASCII-only on purpose, so it runs whatever encoding it is saved in.
"""

from __future__ import annotations

import argparse
import html
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

DESKTOP_JA = "\u30c7\u30b9\u30af\u30c8\u30c3\u30d7"  # "Desktop" in Japanese
TOPICS_PER_PAGE = 20  # topics per page returned by the Kaggle API
RETRY_STATUS = {429, 500, 502, 503, 504}  # rate limit / temporary server errors


def http_status(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status is None:
        for code in RETRY_STATUS:
            if f"{code} " in str(exc):
                return code
    return status


def call_with_retry(func, *args, retries: int = 6, base_wait: float = 10.0, **kwargs):
    """Call func, waiting and retrying on 429 Too Many Requests / 5xx errors."""
    for attempt in range(retries + 1):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            status = http_status(exc)
            if status not in RETRY_STATUS or attempt == retries:
                raise
            wait = min(base_wait * (2 ** attempt), 300.0)
            response = getattr(exc, "response", None)
            retry_after = getattr(response, "headers", {}).get("Retry-After") if response is not None else None
            if retry_after and str(retry_after).isdigit():
                wait = max(wait, float(retry_after))
            print(f"  -> HTTP {status}, waiting {wait:.0f}s before retry ({attempt + 1}/{retries})", file=sys.stderr)
            time.sleep(wait)


def desktop_dir() -> Path:
    """Return the Desktop folder (also handles the OneDrive Desktop on Windows)."""
    home = Path.home()
    candidates = [
        home / "Desktop",
        home / "OneDrive" / "Desktop",
        home / "OneDrive" / DESKTOP_JA,
        home / DESKTOP_JA,
    ]
    for path in candidates:
        if path.is_dir():
            return path
    # create it if none exists
    candidates[0].mkdir(parents=True, exist_ok=True)
    return candidates[0]


def html_to_text(content: str) -> str:
    """Convert an HTML message body to readable plain text."""
    text = re.sub(r"(?i)<br\s*/?>", "\n", content)
    text = re.sub(r"(?i)</(p|div|h[1-6]|li|pre|blockquote|tr)>", "\n", text)
    text = re.sub(r"(?i)<li[^>]*>", "- ", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text).replace("\xa0", " ")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def message_body(message) -> str:
    raw = getattr(message, "raw_markdown", None)
    if raw:
        return raw.strip()
    return html_to_text(getattr(message, "content", "") or "")


def fmt_date(value) -> str:
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M")
    return str(value or "")


def topic_time(topic, by: str) -> datetime:
    value = topic.last_comment_post_date if by == "activity" else topic.post_date
    if by == "activity" and not value:
        value = topic.post_date
    if not isinstance(value, datetime):
        return datetime.min
    return value.replace(tzinfo=None)


def fetch_latest_topics(api: KaggleApi, competition: str, n: int, by: str):
    """Fetch the latest n topics.

    The API is asked for its newest-first order, and one extra page is read so that
    pinned (sticky) old topics at the top cannot push real new ones out. The result is
    then sorted by date on our side, newest first.
    """
    sort_by = "recent" if by == "activity" else "new"
    topics: dict[int, object] = {}
    page = 1
    extra_pages = 1
    while True:
        response = call_with_retry(api.competition_list_topics, competition=competition, sort_by=sort_by, page=page)
        batch = list(response.topics or [])
        for t in batch:
            topics[int(t.id)] = t
        total = response.total_count or 0
        if not batch or page * TOPICS_PER_PAGE >= total:
            break
        if len(topics) >= n:
            if extra_pages == 0:
                break
            extra_pages -= 1
        page += 1
    latest = sorted(topics.values(), key=lambda t: topic_time(t, by), reverse=True)
    return latest[:n]


def render_messages(messages, depth: int = 0) -> list[str]:
    """Render messages and their reply tree as indented text."""
    lines: list[str] = []
    indent = "    " * depth
    for m in messages or []:
        if getattr(m, "is_deleted", False):
            continue
        header = f"{indent}[{m.author_name or '(unknown)'}] {fmt_date(m.post_date)}  (+{m.votes or 0})"
        lines.append(header)
        for body_line in message_body(m).splitlines() or [""]:
            lines.append(f"{indent}  {body_line}")
        lines.append("")
        lines.extend(render_messages(getattr(m, "replies", None), depth + 1))
    return lines


def render_topic(api: KaggleApi, competition: str, topic) -> str:
    response = call_with_retry(api.competition_list_topic_messages, competition, int(topic.id), page_size=-1)
    lines = [
        "=" * 80,
        f"Topic #{topic.id}: {topic.title}",
        f"Author: {topic.author_name}   Posted: {fmt_date(topic.post_date)}",
        f"Votes: {topic.votes or 0}   Comments: {topic.comment_count or 0}",
        f"URL: {topic.topic_url or f'https://www.kaggle.com/competitions/{competition}/discussion/{topic.id}'}",
        "=" * 80,
        "",
    ]
    lines.extend(render_messages(response.messages))
    return "\n".join(lines).rstrip() + "\n"


def safe_filename(name: str, limit: int = 80) -> str:
    name = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", name).strip(" .")
    return name[:limit] or "untitled"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Save the latest N Kaggle competition discussions to a .txt on the Desktop")
    parser.add_argument("competition", help="competition name (last part of the URL, e.g. titanic)")
    parser.add_argument("n", type=int, help="number of latest topics to fetch")
    parser.add_argument(
        "--by",
        choices=["posted", "activity"],
        default="posted",
        help="'posted': newest topics (default); 'activity': topics with the most recent comments",
    )
    parser.add_argument("--split", action="store_true", help="save each topic to its own .txt file")
    parser.add_argument("--out-dir", type=Path, default=None, help="output folder (default: Desktop)")
    parser.add_argument(
        "--delay", type=float, default=2.0, help="seconds to wait between topics, to avoid rate limits (default: 2)"
    )
    parser.add_argument(
        "--topic-ids", type=int, nargs="+", default=None, help="fetch only these topic ids (e.g. ones that failed)"
    )
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("n must be 1 or more")

    api = KaggleApi()
    api.authenticate()

    out_dir = args.out_dir or desktop_dir()
    print(f"Fetching the latest {args.n} topics for '{args.competition}' (by {args.by}) ...")
    topics = fetch_latest_topics(api, args.competition, args.n, args.by)
    if args.topic_ids:
        wanted = set(args.topic_ids)
        topics = [t for t in topics if int(t.id) in wanted]
    if not topics:
        print("No discussions found.")
        return 1
    print(f"{len(topics)} topics found.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.split:
        out_dir = out_dir / f"{args.competition}_latest{args.n}_{stamp}"
        out_dir.mkdir(parents=True, exist_ok=True)

    sections: list[str] = []
    failed: list[int] = []
    for i, topic in enumerate(topics, 1):
        if i > 1 and args.delay > 0:
            time.sleep(args.delay)
        print(f"[{i}/{len(topics)}] #{topic.id} ({fmt_date(topic_time(topic, args.by))}) {topic.title}")
        try:
            text = render_topic(api, args.competition, topic)
        except Exception as exc:  # keep going if one topic fails
            print(f"  -> failed: {exc}", file=sys.stderr)
            failed.append(int(topic.id))
            continue
        if args.split:
            path = out_dir / f"{topic.id}_{safe_filename(topic.title)}.txt"
            path.write_text(text, encoding="utf-8")
        else:
            sections.append(text)

    if args.split:
        print(f"Saved: {out_dir}")
    else:
        path = out_dir / f"{args.competition}_latest{args.n}_{stamp}.txt"
        header = (
            f"Competition: {args.competition}\n"
            f"Fetched: {datetime.now():%Y-%m-%d %H:%M}\n"
            f"Latest {args.n} topics by {args.by}, newest first\n"
            f"Topics: {len(sections)}\n"
            + (f"Failed topic ids: {' '.join(map(str, failed))}\n" if failed else "")
            + "\n"
        )
        path.write_text(header + "\n".join(sections), encoding="utf-8")
        print(f"Saved: {path}")
    if failed:
        print(f"\n{len(failed)} topics failed. Retry them with:", file=sys.stderr)
        print(
            f"  python f_fetch_discussions.py {args.competition} {args.n} --by {args.by} --topic-ids {' '.join(map(str, failed))}",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
