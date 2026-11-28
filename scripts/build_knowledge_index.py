#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_KNOWLEDGE_DIR = ROOT_DIR / "data" / "knowledge"
DEFAULT_DB_PATH = ROOT_DIR / "data" / "knowledge_index.db"
DEFAULT_CHUNK_CHARS = 1200
DEFAULT_OVERLAP_CHARS = 160

SECTION_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)?")
STOP_TOKENS = {
    "的",
    "了",
    "和",
    "是",
    "在",
    "有",
    "与",
    "或",
    "及",
    "等",
    "这",
    "那",
    "一个",
    "一些",
    "我",
    "你",
    "他",
    "她",
    "the",
    "and",
    "or",
    "for",
    "with",
    "this",
    "that",
}

with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    try:
        import jieba  # type: ignore
    except Exception:  # noqa: BLE001
        jieba = None


def tokenize(text: str) -> str:
    if jieba is not None:
        raw_tokens = jieba.cut(text, cut_all=False)
    else:
        raw_tokens = TOKEN_RE.findall(text)

    tokens: list[str] = []
    for raw in raw_tokens:
        token = raw.strip().lower()
        if not token or token in STOP_TOKENS:
            continue
        if not TOKEN_RE.search(token):
            continue
        tokens.append(token)
    return " ".join(tokens)


def iter_markdown_files(knowledge_dir: Path) -> Iterable[Path]:
    for path in sorted(knowledge_dir.rglob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        if any(part.startswith(".") for part in path.parts):
            continue
        yield path


def parse_sections(markdown: str, fallback_title: str) -> list[tuple[str, str]]:
    matches = list(SECTION_RE.finditer(markdown))
    if not matches:
        body = markdown.strip()
        return [(fallback_title, body)] if body else []

    sections: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        title = re.sub(r"\s+", " ", match.group(1).strip().strip("#")).strip()
        body = markdown[start:end].strip()
        if body:
            sections.append((title, body))
    return sections


def _safety_prefix(content: str) -> str:
    lines = []
    for line in content.splitlines()[:10]:
        if "免责声明" in line or "安全边界" in line:
            lines.append(line.strip())
    return "\n\n".join(lines)


def split_content(content: str, max_chars: int, overlap_chars: int) -> list[str]:
    content = content.strip()
    if len(content) <= max_chars:
        return [content]

    prefix = _safety_prefix(content)
    chunks: list[str] = []
    start = 0
    step = max(1, max_chars - overlap_chars)
    while start < len(content):
        end = min(len(content), start + max_chars)
        chunk = content[start:end].strip()
        if prefix and prefix not in chunk:
            chunk = f"{prefix}\n\n{chunk}"
        if chunk:
            chunks.append(chunk)
        if end >= len(content):
            break
        start += step
    return chunks


def infer_chunk_type(source_file: str, section_title: str, content: str) -> str:
    primary_text = f"{source_file} {section_title}".lower()
    if any(word in primary_text for word in ["safety", "安全", "风险", "自杀", "自伤", "危机", "急诊", "热线"]):
        return "safety"
    if any(word in primary_text for word in ["phq", "assessment", "量表", "评分", "筛查", "评估", "分层"]):
        return "assessment"
    if any(word in primary_text for word in ["cbt", "technique", "行为激活", "认知", "睡眠卫生", "问题解决", "技术"]):
        return "technique"
    if any(word in primary_text for word in ["symptom", "症状", "表现", "低落", "兴趣", "睡眠", "食欲", "精力", "注意力"]):
        return "symptom"

    body = "\n".join(
        line for line in content.splitlines() if "免责声明" not in line and "安全边界" not in line
    ).lower()
    if any(word in body for word in ["自杀", "自伤", "危机", "急诊", "热线"]):
        return "safety"
    if any(word in body for word in ["phq", "量表", "评分", "筛查", "评估", "分层"]):
        return "assessment"
    if any(word in body for word in ["cbt", "行为激活", "认知", "睡眠卫生", "问题解决", "技术"]):
        return "technique"
    if any(word in body for word in ["症状", "表现", "低落", "兴趣", "睡眠", "食欲", "精力", "注意力"]):
        return "symptom"
    return "general"


def collect_chunks(knowledge_dir: Path, max_chars: int, overlap_chars: int) -> list[dict]:
    chunks: list[dict] = []
    for path in iter_markdown_files(knowledge_dir):
        source_file = path.relative_to(knowledge_dir).as_posix()
        markdown = path.read_text(encoding="utf-8")
        source_sha1 = hashlib.sha1(markdown.encode("utf-8")).hexdigest()
        source_modified_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
        sections = parse_sections(markdown, path.stem.replace("_", " "))
        for section_index, (section_title, content) in enumerate(sections):
            content_chunks = split_content(content, max_chars, overlap_chars)
            for chunk_index, chunk_content in enumerate(content_chunks):
                chunk_type = infer_chunk_type(source_file, section_title, chunk_content)
                chunk_id = hashlib.sha1(
                    f"{source_file}\n{section_title}\n{chunk_index}\n{chunk_content}".encode("utf-8")
                ).hexdigest()[:20]
                metadata = {
                    "source_file": source_file,
                    "section_title": section_title,
                    "section_index": section_index,
                    "chunk_index": chunk_index,
                    "chunks_in_section": len(content_chunks),
                    "chunk_type": chunk_type,
                    "content_sha1": hashlib.sha1(chunk_content.encode("utf-8")).hexdigest(),
                    "source_sha1": source_sha1,
                    "source_modified_at": source_modified_at,
                }
                chunks.append(
                    {
                        "id": chunk_id,
                        "source_file": source_file,
                        "section_title": section_title,
                        "content": chunk_content,
                        "char_count": len(chunk_content),
                        "chunk_type": chunk_type,
                        "metadata": metadata,
                    }
                )
    return chunks


def ensure_fts5_available(conn: sqlite3.Connection) -> None:
    try:
        conn.execute("CREATE VIRTUAL TABLE temp.__fts5_check USING fts5(content)")
        conn.execute("DROP TABLE temp.__fts5_check")
    except sqlite3.Error as exc:
        raise RuntimeError("SQLite FTS5 is not available in this Python runtime") from exc


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode=DELETE;
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY,
            source_file TEXT NOT NULL,
            section_title TEXT NOT NULL,
            content TEXT NOT NULL,
            char_count INTEGER NOT NULL,
            chunk_type TEXT NOT NULL,
            metadata TEXT NOT NULL
        );

        CREATE INDEX idx_chunks_source_file ON chunks(source_file);
        CREATE INDEX idx_chunks_chunk_type ON chunks(chunk_type);

        CREATE TABLE index_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            chunk_id UNINDEXED,
            source_file,
            section_title,
            content_tokens
        );
        """
    )


def build_index(
    knowledge_dir: Path,
    db_path: Path,
    max_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> dict:
    if not knowledge_dir.exists():
        raise FileNotFoundError(f"Knowledge directory does not exist: {knowledge_dir}")

    chunks = collect_chunks(knowledge_dir, max_chars, overlap_chars)
    if not chunks:
        raise RuntimeError(f"No Markdown chunks found under {knowledge_dir}")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    temp_file = tempfile.NamedTemporaryFile(prefix=f".{db_path.name}.", suffix=".tmp", dir=db_path.parent, delete=False)
    temp_file.close()
    temp_path = Path(temp_file.name)

    try:
        conn = sqlite3.connect(str(temp_path))
        ensure_fts5_available(conn)
        create_schema(conn)
        with conn:
            for chunk in chunks:
                conn.execute(
                    """
                    INSERT INTO chunks(id, source_file, section_title, content, char_count, chunk_type, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk["id"],
                        chunk["source_file"],
                        chunk["section_title"],
                        chunk["content"],
                        chunk["char_count"],
                        chunk["chunk_type"],
                        json.dumps(chunk["metadata"], ensure_ascii=False, sort_keys=True),
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO chunks_fts(chunk_id, source_file, section_title, content_tokens)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        chunk["id"],
                        tokenize(chunk["source_file"]),
                        tokenize(chunk["section_title"]),
                        tokenize(chunk["content"]),
                    ),
                )

            sources = {
                chunk["metadata"]["source_file"]: {
                    "sha1": chunk["metadata"]["source_sha1"],
                    "modified_at": chunk["metadata"]["source_modified_at"],
                }
                for chunk in chunks
            }
            manifest = {
                "schema_version": 3,
                "built_at": datetime.now(timezone.utc).isoformat(),
                "knowledge_dir": str(knowledge_dir),
                "chunk_count": len(chunks),
                "sources": dict(sorted(sources.items())),
            }
            conn.execute(
                "INSERT INTO index_metadata(key, value) VALUES (?, ?)",
                ("manifest", json.dumps(manifest, ensure_ascii=False, sort_keys=True)),
            )
        conn.execute("VACUUM")
        conn.close()
        os.replace(temp_path, db_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    docs = sorted({chunk["source_file"] for chunk in chunks})
    type_counts = Counter(chunk["chunk_type"] for chunk in chunks)
    return {
        "db_path": str(db_path),
        "db_size_bytes": db_path.stat().st_size,
        "document_count": len(docs),
        "chunk_count": len(chunks),
        "chunk_type_counts": dict(sorted(type_counts.items())),
        "tokenizer": "jieba" if jieba is not None else "fallback",
        "manifest_built_at": manifest["built_at"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the local SQLite FTS5 knowledge index.")
    parser.add_argument("--knowledge-dir", type=Path, default=DEFAULT_KNOWLEDGE_DIR)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS)
    parser.add_argument("--overlap-chars", type=int, default=DEFAULT_OVERLAP_CHARS)
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the full index.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.overlap_chars >= args.chunk_chars:
        raise SystemExit("--overlap-chars must be smaller than --chunk-chars")
    stats = build_index(
        knowledge_dir=args.knowledge_dir.resolve(),
        db_path=args.db_path.resolve(),
        max_chars=args.chunk_chars,
        overlap_chars=args.overlap_chars,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
