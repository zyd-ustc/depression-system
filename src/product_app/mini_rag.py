from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import tempfile
import warnings
from pathlib import Path
from typing import Any, Sequence

from product_app.config import ROOT_DIR, settings

logger = logging.getLogger(__name__)

DEFAULT_KNOWLEDGE_DIR = ROOT_DIR / "data" / "knowledge"
DEFAULT_DB_PATH = ROOT_DIR / "data" / "knowledge_index.db"
DEFAULT_TOP_K = 3
DEFAULT_MAX_CHARS = 1800
MIN_QUERY_CHARS = 2
RAG_NOTE = "知识库内容仅供心理支持对话参考，不能替代诊断、治疗或危机干预。"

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
    "最近",
    "觉得",
    "感觉",
    "总是",
    "有点",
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


def _tokenize(text: str) -> list[str]:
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
    return tokens


def _escape_fts_token(token: str) -> str:
    return '"' + token.replace('"', '""') + '"'


def _build_match_query(text: str, max_tokens: int = 20) -> str:
    tokens: list[str] = []
    seen: set[str] = set()
    for token in _tokenize(text):
        if token in seen:
            continue
        seen.add(token)
        tokens.append(token)
        if len(tokens) >= max_tokens:
            break
    return " OR ".join(_escape_fts_token(token) for token in tokens)


class MiniRAG:
    """Thread-safe lightweight SQLite FTS5 knowledge retriever."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        knowledge_dir: str | Path | None = None,
        top_k: int = DEFAULT_TOP_K,
        max_chars: int = DEFAULT_MAX_CHARS,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.knowledge_dir = Path(knowledge_dir) if knowledge_dir is not None else DEFAULT_KNOWLEDGE_DIR
        self.top_k = top_k
        self.max_chars = max_chars

    @property
    def is_available(self) -> bool:
        return self.db_path.exists()

    def _open_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def ensure_index(self) -> bool:
        """Build or refresh FTS5 index when missing or older than Markdown sources."""
        if not self.knowledge_dir.exists():
            return self.db_path.exists()

        md_files = [
            path
            for path in sorted(self.knowledge_dir.rglob("*.md"))
            if path.name.lower() != "readme.md" and not any(part.startswith(".") for part in path.parts)
        ]
        if not md_files:
            return self.db_path.exists()

        needs_rebuild = not self.db_path.exists()
        if not needs_rebuild:
            db_mtime = self.db_path.stat().st_mtime
            latest_md_mtime = max(path.stat().st_mtime for path in md_files)
            if latest_md_mtime > db_mtime:
                needs_rebuild = True
            else:
                expected_sources = {path.relative_to(self.knowledge_dir).as_posix() for path in md_files}
                try:
                    with self._open_conn() as conn:
                        rows = conn.execute("SELECT DISTINCT source_file FROM chunks").fetchall()
                        indexed_sources = {str(row["source_file"]) for row in rows}
                    if indexed_sources != expected_sources:
                        needs_rebuild = True
                except sqlite3.Error:
                    needs_rebuild = True

        if not needs_rebuild:
            return True

        try:
            self._rebuild_from_markdown(md_files)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to auto-build MiniRAG index: %s", exc)
            return self.db_path.exists()

    def _rebuild_from_markdown(self, md_files: list[Path]) -> None:
        chunks: list[dict[str, Any]] = []
        for path in md_files:
            source_file = path.relative_to(self.knowledge_dir).as_posix()
            markdown = path.read_text(encoding="utf-8")
            matches = list(SECTION_RE.finditer(markdown))
            if not matches:
                sections = [(path.stem.replace("_", " "), markdown.strip())]
            else:
                sections = []
                for idx, match in enumerate(matches):
                    start = match.end()
                    end = matches[idx + 1].start() if idx + 1 < len(matches) else len(markdown)
                    title = re.sub(r"\s+", " ", match.group(1).strip().strip("#")).strip()
                    body = markdown[start:end].strip()
                    if body:
                        sections.append((title, body))

            for section_title, body in sections:
                if not body:
                    continue
                chunk_id = hashlib.sha1(f"{source_file}\n{section_title}\n{body}".encode("utf-8")).hexdigest()[:20]
                chunk_type = self._infer_chunk_type(source_file, section_title)
                chunks.append(
                    {
                        "id": chunk_id,
                        "source_file": source_file,
                        "section_title": section_title,
                        "content": body[:1600],
                        "char_count": min(len(body), 1600),
                        "chunk_type": chunk_type,
                    }
                )

        if not chunks:
            return

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        temp_file = tempfile.NamedTemporaryFile(
            prefix=f".{self.db_path.name}.",
            suffix=".tmp",
            dir=self.db_path.parent,
            delete=False,
        )
        temp_file.close()
        temp_path = Path(temp_file.name)
        try:
            with sqlite3.connect(str(temp_path)) as conn:
                conn.executescript(
                    """
                    CREATE TABLE chunks (
                        id TEXT PRIMARY KEY,
                        source_file TEXT NOT NULL,
                        section_title TEXT NOT NULL,
                        content TEXT NOT NULL,
                        char_count INTEGER NOT NULL,
                        chunk_type TEXT NOT NULL,
                        metadata TEXT NOT NULL
                    );
                    CREATE VIRTUAL TABLE chunks_fts USING fts5(
                        chunk_id UNINDEXED,
                        source_file,
                        section_title,
                        content_tokens
                    );
                    """
                )
                for chunk in chunks:
                    conn.execute(
                        "INSERT INTO chunks(id, source_file, section_title, content, char_count, chunk_type, metadata) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            chunk["id"],
                            chunk["source_file"],
                            chunk["section_title"],
                            chunk["content"],
                            chunk["char_count"],
                            chunk["chunk_type"],
                            "{}",
                        ),
                    )
                    conn.execute(
                        "INSERT INTO chunks_fts(chunk_id, source_file, section_title, content_tokens) VALUES (?, ?, ?, ?)",
                        (
                            chunk["id"],
                            " ".join(_tokenize(chunk["source_file"])),
                            " ".join(_tokenize(chunk["section_title"])),
                            " ".join(_tokenize(chunk["content"])),
                        ),
                    )
            temp_path.replace(self.db_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    @staticmethod
    def _infer_chunk_type(source_file: str, section_title: str) -> str:
        text = f"{source_file} {section_title}".lower()
        if any(w in text for w in ["safety", "boundary", "referral", "安全", "风险", "危机", "边界", "转介", "就医", "红线"]):
            return "safety"
        if any(w in text for w in ["phq", "assessment", "量表", "评估", "分型"]):
            return "assessment"
        if any(
            w in text
            for w in ["cbt", "grounding", "cbti", "行为激活", "认知", "睡眠", "着陆", "呼吸", "问题解决", "沟通", "支持", "调节"]
        ):
            return "technique"
        if any(w in text for w in ["symptom", "症状", "表现", "共病", "躯体"]):
            return "symptom"
        return "general"

    def get_index_stats(self) -> dict[str, Any]:
        if not self.is_available:
            return {"ready": False, "chunk_count": 0}
        try:
            with self._open_conn() as conn:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
                count = int(row["cnt"]) if row else 0
            return {"ready": count > 0, "chunk_count": count}
        except sqlite3.Error:
            return {"ready": False, "chunk_count": 0}

    def retrieve(
        self,
        user_message: str,
        current_topic: str | None = None,
        chunk_type: str | Sequence[str] | None = None,
        top_k: int | None = None,
        max_chars: int | None = None,
    ) -> dict[str, Any]:
        # Clean query without template prefixes like "当前主题：" or "用户表达："
        query_parts = [part.strip() for part in [current_topic or "", user_message] if part and part.strip()]
        clean_query = " ".join(query_parts)
        limit = top_k or self.top_k
        char_limit = max_chars or self.max_chars

        if len(clean_query) < MIN_QUERY_CHARS:
            return self._empty_result(clean_query, "query_too_short", char_limit)

        if not self.is_available:
            self.ensure_index()
        if not self.is_available:
            return self._empty_result(clean_query, "index_missing", char_limit)

        match_query = _build_match_query(clean_query)
        if not match_query:
            return self._empty_result(clean_query, "query_too_short", char_limit)

        try:
            rows = self._search(match_query, chunk_type, max(limit * 2, 6))
            if not rows and chunk_type:
                # Fallback to unfiltered search when intent-filtered retrieval finds nothing.
                rows = self._search(match_query, None, max(limit * 2, 6))
        except sqlite3.Error as exc:
            logger.warning("MiniRAG retrieval failed: %s", exc)
            result = self._empty_result(clean_query, "error", char_limit)
            result["error"] = str(exc)
            return result

        if not rows:
            return self._empty_result(clean_query, "no_match", char_limit)

        retrieved: list[dict[str, Any]] = []
        total_chars = 0
        for row in rows:
            if len(retrieved) >= limit:
                break
            content = str(row["content"])
            remaining = char_limit - total_chars
            if remaining <= 0:
                break
            if len(content) > remaining:
                content = content[:remaining].rstrip()
            if not content:
                continue
            total_chars += len(content)
            retrieved.append(
                {
                    "id": row["id"],
                    "source": row["source_file"],
                    "section": row["section_title"],
                    "content": content,
                    "type": row["chunk_type"],
                    "rank": len(retrieved) + 1,
                    "score": float(row["score"]),
                    "char_count": len(content),
                }
            )

        if not retrieved:
            return self._empty_result(clean_query, "no_match", char_limit)

        return {
            "query": clean_query,
            "retrieved_chunks": retrieved,
            "total_chunks_returned": len(retrieved),
            "total_chars": total_chars,
            "max_chars_limit": char_limit,
            "status": "success",
            "note": RAG_NOTE,
        }

    def _search(
        self,
        match_query: str,
        chunk_type: str | Sequence[str] | None,
        candidate_limit: int,
    ) -> list[dict[str, Any]]:
        where_extra = ""
        params: list[Any] = [match_query]
        if chunk_type:
            types = [chunk_type] if isinstance(chunk_type, str) else [t for t in chunk_type if t]
            if types:
                placeholders = ", ".join("?" for _ in types)
                where_extra = f" AND c.chunk_type IN ({placeholders})"
                params.extend(types)
        params.append(candidate_limit)

        with self._open_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    c.id,
                    c.source_file,
                    c.section_title,
                    c.content,
                    c.char_count,
                    c.chunk_type,
                    bm25(chunks_fts) AS bm25_score
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.chunk_id
                WHERE chunks_fts MATCH ?{where_extra}
                ORDER BY bm25_score ASC
                LIMIT ?
                """,
                params,
            ).fetchall()

        return [
            {
                "id": row["id"],
                "source_file": row["source_file"],
                "section_title": row["section_title"],
                "content": row["content"],
                "char_count": row["char_count"],
                "chunk_type": row["chunk_type"],
                "score": round(1.0 / (rank + 1), 4),
            }
            for rank, row in enumerate(rows, start=1)
        ]

    @staticmethod
    def _empty_result(query: str, status: str, max_chars: int) -> dict[str, Any]:
        return {
            "query": query,
            "retrieved_chunks": [],
            "total_chunks_returned": 0,
            "total_chars": 0,
            "max_chars_limit": max_chars,
            "status": status,
            "note": RAG_NOTE,
        }

    @staticmethod
    def format_for_prompt(rag_result: dict[str, Any]) -> str:
        chunks = rag_result.get("retrieved_chunks") or []
        if not chunks:
            return ""
        lines = ["【内部参考资料（勿向用户提及“知识库”或“资料来源”）】"]
        for chunk in chunks:
            lines.append(f"- [{chunk['section']} | {chunk['type']}] {str(chunk['content']).strip()}")
        return "\n".join(lines)


_DEFAULT_MINI_RAG: MiniRAG | None = None


def get_mini_rag() -> MiniRAG:
    global _DEFAULT_MINI_RAG
    if _DEFAULT_MINI_RAG is None:
        _DEFAULT_MINI_RAG = MiniRAG(
            db_path=settings.MINI_RAG_DB_PATH,
            knowledge_dir=settings.MINI_RAG_KNOWLEDGE_DIR,
            top_k=settings.MINI_RAG_TOP_K,
            max_chars=settings.MINI_RAG_MAX_CHARS,
        )
    return _DEFAULT_MINI_RAG
