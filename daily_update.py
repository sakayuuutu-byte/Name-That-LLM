"""Daily incremental update of a Kaggle competition's discussions.

Each run fetches only topics that are new or got new comments since the last run
(however long ago that was: if the PC was off for days, everything from those days is fetched),
stores them one file per topic, and rebuilds:

    <out>/<competition>_all.txt              every topic, most recently active first
    <out>/<competition>_all_clean.txt        same, trimmed by clean_discussions.py
    <out>/updates/<competition>_<date>.txt   only what was new / updated in this run

<out> defaults to Desktop/<competition>_discussions. The first run fetches everything.

Requirements: Python 3.11+, `pip install --upgrade kaggle six`, `kaggle auth login`.
f_fetch_discussions.py and clean_discussions.py must be in the same folder as this file.

Usage:
    python daily_update.py <competition>
    python daily_update.py <competition> --out-dir D:/kaggle/discussions --delay 3

This file is ASCII-only on purpose, so it runs whatever encoding it is saved in.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import clean_discussions  # noqa: E402
from f_fetch_discussions import (  # noqa: E402
    TOPICS_PER_PAGE,
    KaggleApi,
    call_with_retry,
    desktop_dir,
    render_topic,
    topic_time,
)

STATE_FILE = "state.json"


def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"topics": {}}


def save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def activity_key(topic) -> str:
    """What changes when a topic gets a new comment (or is new)."""
    return f"{topic_time(topic, 'activity').isoformat()}|{topic.comment_count or 0}"


def find_changed_topics(api: KaggleApi, competition: str, known: dict, full_scan: bool):
    """Return topics that are new or have new activity, scanning most-recent-first.

    Stops after a whole page with no changes (older pages are then unchanged too),
    unless full_scan is set.
    """
    changed = []
    page = 1
    while True:
        response = call_with_retry(api.competition_list_topics, competition=competition, sort_by="recent", page=page)
        batch = list(response.topics or [])
        page_changes = [t for t in batch if known.get(str(t.id), {}).get("key") != activity_key(t)]
        changed.extend(page_changes)
        total = response.total_count or 0
        if not batch or page * TOPICS_PER_PAGE >= total:
            break
        if not page_changes and not full_scan and known:
            break
        page += 1
    return changed


def rebuild_outputs(out_dir: Path, competition: str, state: dict) -> Path:
    topics_dir = out_dir / "topics"
    ordered = sorted(state["topics"].items(), key=lambda kv: kv[1]["key"], reverse=True)
    sections = []
    for topic_id, _ in ordered:
        path = topics_dir / f"{topic_id}.txt"
        if path.exists():
            sections.append(path.read_text(encoding="utf-8"))
    header = (
        f"Competition: {competition}\n"
        f"Fetched: {datetime.now():%Y-%m-%d %H:%M}\n"
        f"Topics: {len(sections)} (most recently active first)\n\n"
    )
    all_path = out_dir / f"{competition}_all.txt"
    all_path.write_text(header + "\n".join(sections), encoding="utf-8")
    clean_discussions.main([str(all_path), "-o", str(out_dir / f"{competition}_all_clean.txt")])
    return all_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch new / updated Kaggle discussions and merge them into one file")
    ap.add_argument("competition", help="competition name (last part of the URL, e.g. titanic)")
    ap.add_argument("--out-dir", type=Path, default=None, help="data folder (default: Desktop/<competition>_discussions)")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between topics, to avoid rate limits")
    ap.add_argument("--full-scan", action="store_true", help="check every topic, not only the recent pages")
    args = ap.parse_args(argv)

    out_dir = args.out_dir or (desktop_dir() / f"{args.competition}_discussions")
    (out_dir / "topics").mkdir(parents=True, exist_ok=True)
    (out_dir / "updates").mkdir(exist_ok=True)
    state_path = out_dir / STATE_FILE
    state = load_state(state_path)

    api = KaggleApi()
    api.authenticate()

    now = datetime.now()
    last_run = state.get("last_run")
    since = f"since last run {last_run[:16].replace('T', ' ')}" if last_run else "first run: all topics"
    print(f"[{now:%Y-%m-%d %H:%M}] Checking '{args.competition}' ({len(state['topics'])} topics known, {since}) ...")
    # topics that failed last time may sit on older pages: scan everything once more
    full_scan = args.full_scan or bool(state.get("failed"))
    changed = find_changed_topics(api, args.competition, state["topics"], full_scan)
    if not changed:
        print("No new or updated topics.")
        state["last_run"] = now.isoformat()
        save_state(state_path, state)
        return 0
    print(f"{len(changed)} new or updated topics.")

    update_sections, failed = [], []
    for i, topic in enumerate(changed, 1):
        if i > 1 and args.delay > 0:
            time.sleep(args.delay)
        tid = str(topic.id)
        status = "updated" if tid in state["topics"] else "new"
        print(f"[{i}/{len(changed)}] ({status}) #{tid} {topic.title}")
        try:
            text = render_topic(api, args.competition, topic)
        except Exception as exc:  # keep going; it is retried on the next run
            print(f"  -> failed: {exc}", file=sys.stderr)
            failed.append(tid)
            continue
        (out_dir / "topics" / f"{tid}.txt").write_text(text, encoding="utf-8")
        state["topics"][tid] = {"key": activity_key(topic), "title": topic.title, "fetched": datetime.now().isoformat()}
        save_state(state_path, state)  # save after each topic so an interrupted run loses nothing
        update_sections.append(f"[{status.upper()}]\n{text}")

    state["failed"] = failed
    state["last_run"] = now.isoformat()
    save_state(state_path, state)
    if update_sections:
        stamp = datetime.now().strftime("%Y%m%d_%H%M")
        upd = out_dir / "updates" / f"{args.competition}_{stamp}.txt"
        upd.write_text(
            f"Competition: {args.competition}\nFetched: {datetime.now():%Y-%m-%d %H:%M}\n"
            f"Period: {since}\n"
            f"New or updated topics: {len(update_sections)}\n\n" + "\n".join(update_sections),
            encoding="utf-8",
        )
        print(f"Updates: {upd}")
    all_path = rebuild_outputs(out_dir, args.competition, state)
    print(f"All topics: {all_path}")
    if failed:
        print(f"{len(failed)} topics failed; they will be retried on the next run.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
