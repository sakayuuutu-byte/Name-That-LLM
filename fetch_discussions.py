"""Kaggle コンペの Discussion を取得し、デスクトップに .txt で出力するスクリプト。

前提:
    pip install --upgrade kaggle        # Kaggle CLI 2.2.0 以上
    kaggle auth login                   # もしくは KAGGLE_API_TOKEN / ~/.kaggle/access_token

使い方:
    python fetch_discussions.py <competition>
    python fetch_discussions.py <competition> --max-topics 30 --sort-by top
    python fetch_discussions.py <competition> --split      # トピックごとに別ファイル

<competition> はコンペ URL の末尾 (例: https://www.kaggle.com/competitions/titanic なら titanic)。
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from datetime import datetime
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

TOPICS_PER_PAGE = 20  # Kaggle API のトピック一覧の 1 ページあたり件数


def desktop_dir() -> Path:
    """デスクトップのパスを返す (Windows の OneDrive デスクトップにも対応)。"""
    home = Path.home()
    candidates = [
        home / "Desktop",
        home / "OneDrive" / "Desktop",
        home / "OneDrive" / "デスクトップ",
        home / "デスクトップ",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    # 見つからなければ作成する
    candidates[0].mkdir(parents=True, exist_ok=True)
    return candidates[0]


def html_to_text(content: str) -> str:
    """HTML 本文を読みやすいプレーンテキストに変換する。"""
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


def fetch_topics(api: KaggleApi, competition: str, sort_by: str | None, max_topics: int | None):
    """トピック一覧をページをまたいで取得する。"""
    topics = []
    page = 1
    while True:
        response = api.competition_list_topics(competition=competition, sort_by=sort_by, page=page)
        batch = list(response.topics or [])
        topics.extend(batch)
        if max_topics is not None and len(topics) >= max_topics:
            return topics[:max_topics]
        total = response.total_count or 0
        if not batch or page * TOPICS_PER_PAGE >= total:
            return topics
        page += 1


def render_messages(messages, depth: int = 0) -> list[str]:
    """メッセージとその返信ツリーをインデント付きのテキストにする。"""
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
    response = api.competition_list_topic_messages(competition, int(topic.id), page_size=-1)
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
    parser = argparse.ArgumentParser(description="Kaggle Discussion をデスクトップに .txt で保存します")
    parser.add_argument("competition", help="コンペ名 (URL の末尾, 例: titanic)")
    parser.add_argument("--max-topics", type=int, default=None, help="取得するトピック数の上限 (既定: すべて)")
    parser.add_argument(
        "--sort-by",
        default=None,
        choices=KaggleApi.valid_topic_sort_by,
        help="トピックの並び順",
    )
    parser.add_argument("--split", action="store_true", help="トピックごとに別の .txt に分けて保存する")
    parser.add_argument("--out-dir", type=Path, default=None, help="出力先 (既定: デスクトップ)")
    args = parser.parse_args(argv)

    api = KaggleApi()
    api.authenticate()

    out_dir = args.out_dir or desktop_dir()
    print(f"Fetching topic list for '{args.competition}' ...")
    topics = fetch_topics(api, args.competition, args.sort_by, args.max_topics)
    if not topics:
        print("Discussion が見つかりませんでした。")
        return 1
    print(f"{len(topics)} topics found.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.split:
        out_dir = out_dir / f"{args.competition}_discussions_{stamp}"
        out_dir.mkdir(parents=True, exist_ok=True)

    sections: list[str] = []
    for i, topic in enumerate(topics, 1):
        print(f"[{i}/{len(topics)}] #{topic.id} {topic.title}")
        try:
            text = render_topic(api, args.competition, topic)
        except Exception as exc:  # 1 件失敗しても残りは続ける
            print(f"  -> 取得失敗: {exc}", file=sys.stderr)
            continue
        if args.split:
            path = out_dir / f"{topic.id}_{safe_filename(topic.title)}.txt"
            path.write_text(text, encoding="utf-8")
        else:
            sections.append(text)

    if args.split:
        print(f"保存しました: {out_dir}")
    else:
        path = out_dir / f"{args.competition}_discussions_{stamp}.txt"
        header = (
            f"Competition: {args.competition}\n"
            f"Fetched: {datetime.now():%Y-%m-%d %H:%M}\n"
            f"Topics: {len(sections)}\n\n"
        )
        path.write_text(header + "\n".join(sections), encoding="utf-8")
        print(f"保存しました: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
