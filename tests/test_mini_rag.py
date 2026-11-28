from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from product_app.mini_rag import MiniRAG, _build_match_query  # noqa: E402


def test_mini_rag_auto_builds_and_retrieves_from_knowledge_dir(tmp_path: Path) -> None:
    db_path = tmp_path / "knowledge_index.db"
    rag = MiniRAG(
        db_path=db_path,
        knowledge_dir=ROOT_DIR / "data" / "knowledge",
        top_k=2,
        max_chars=1200,
    )
    assert rag.ensure_index() is True
    stats = rag.get_index_stats()
    assert stats["ready"] is True
    assert stats["chunk_count"] >= 4

    result = rag.retrieve("入睡困难和早醒怎么办", current_topic="睡眠质量")
    assert result["status"] == "success"
    assert result["total_chunks_returned"] >= 1
    assert result["query"] == "睡眠质量 入睡困难和早醒怎么办"


def test_mini_rag_no_template_noise_in_match_query() -> None:
    query = _build_match_query("睡眠质量 最近入睡困难")
    assert "当前主题" not in query
    assert "用户表达" not in query


def test_mini_rag_thread_safe_concurrent_queries(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent_kb.db"
    rag = MiniRAG(
        db_path=db_path,
        knowledge_dir=ROOT_DIR / "data" / "knowledge",
        top_k=2,
    )
    assert rag.ensure_index() is True

    def _query(idx: int) -> str:
        res = rag.retrieve(f"情绪低落失眠问题 {idx}", current_topic="情绪低落")
        return res["status"]

    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = list(pool.map(_query, range(18)))

    assert all(status == "success" for status in statuses)
