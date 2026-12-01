"""bink 记忆库（SQLite）。

分两层：

* **情节记忆**：所有对话/事件按时间落库，可回放、可按人格（namespace）隔离。
* **检索**：优先用 SQLite FTS5（trigram，支持中文子串）搜历史，短查询退化为 LIKE；
  若配置了嵌入器（``embedder.py``），再加一路向量召回，做「关键词 + 语义」混合检索。

用法::

    from memory import MemoryStore

    mem = MemoryStore("memory/bink_memory.db", namespace="bink")
    mem.add("user", "今天在玩艾尔登法环")
    mem.add("assistant", "大树守卫很难打呢～")
    print(mem.search("法环", limit=3))
    print(mem.context("法环怎么打", limit=3))

向量检索是可选的：不装嵌入模型时，行为与纯关键词版完全一致。
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from embedder import BaseEmbedder, NullEmbedder, cosine

_TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

#: 来源 -> (domain, self_relevant)：游戏相关的记忆自动打标，供自我相关检索。
SOURCE_TAGS: dict[str, tuple[str, bool]] = {
    "game_teach": ("clash_royale", True),
    "game_learn": ("clash_royale", True),
    "game_battle": ("clash_royale", True),
    "game_cards": ("clash_royale", True),
    "game_play": ("clash_royale", False),
    "game_explore": ("clash_royale", False),
}


class MemoryStore:
    def __init__(self, path: str | Path, namespace: str = "bink",
                 embedder: BaseEmbedder | None = None):
        self.path = Path(path)
        self.namespace = namespace
        self.embedder = embedder or NullEmbedder()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._has_fts = self._init_schema()

    # ------------------------------------------------------------------ 建表
    def _init_schema(self) -> bool:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    namespace TEXT NOT NULL,
                    role TEXT NOT NULL,
                    source TEXT DEFAULT '',
                    content TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_ns_ts ON messages(namespace, ts)"
            )
            # 兼容旧库：补 embedding 列。
            cols = {row[1] for row in self._conn.execute("PRAGMA table_info(messages)")}
            if "embedding" not in cols:
                self._conn.execute("ALTER TABLE messages ADD COLUMN embedding BLOB")
            # P1：分域/重要性/情绪/自我相关（旧库自动补列）。
            for name, ddl in (
                ("domain", "TEXT DEFAULT ''"),
                ("importance", "REAL DEFAULT 0"),
                ("valence", "REAL DEFAULT 0"),
                ("self_relevant", "INTEGER DEFAULT 0"),
            ):
                if name not in cols:
                    self._conn.execute(f"ALTER TABLE messages ADD COLUMN {name} {ddl}")
        try:
            with self._conn:
                self._conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts
                    USING fts5(content, content='messages', content_rowid='id', tokenize='trigram')
                    """
                )
                self._conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
                        INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
                    END
                    """
                )
                self._conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
                        INSERT INTO messages_fts(messages_fts, rowid, content)
                        VALUES ('delete', old.id, old.content);
                    END
                    """
                )
                # 旧库补建 FTS 索引：外部内容表不会自动索引已有行。
                try:
                    total = self._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
                    indexed = self._conn.execute("SELECT COUNT(*) FROM messages_fts").fetchone()[0]
                    if total and not indexed:
                        self._conn.execute(
                            "INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")
                except sqlite3.OperationalError:
                    pass
            return True
        except sqlite3.OperationalError:
            return False

    # ------------------------------------------------------------------ 写入
    def add(self, role: str, content: str, source: str = "", ts: float | None = None,
            domain: str | None = None, importance: float = 0.0, valence: float = 0.0,
            self_relevant: bool | None = None) -> None:
        if not content:
            return
        # 按来源自动打标（game_* -> 皇室战争 + 自我相关）
        if domain is None:
            tag = SOURCE_TAGS.get(source)
            if tag:
                domain = tag[0]
                if self_relevant is None:
                    self_relevant = tag[1]
        if self_relevant is None:
            self_relevant = False
        if importance == 0.0 and self_relevant:
            importance = 0.6
        blob = None
        if self.embedder.available:
            vecs = self.embedder.embed([content])
            if vecs:
                blob = np.asarray(vecs[0], dtype=np.float32).tobytes()
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO messages(ts, namespace, role, source, content, embedding, "
                    "domain, importance, valence, self_relevant) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (ts if ts is not None else time.time(), self.namespace, role, source,
                     content, blob, domain or "", float(importance), float(valence),
                     1 if self_relevant else 0),
                )

    # ------------------------------------------------------------------ 检索
    def _terms(self, query: str) -> list[str]:
        """提取检索词：英文按词，中文长句切成 3-gram（配合 FTS5 trigram）。"""
        raw = _TOKEN_RE.findall(query or "")
        terms: list[str] = []
        for tok in raw:
            if len(tok) < 2:
                continue
            if _CJK_RE.search(tok) and len(tok) > 3:
                terms.extend(tok[i:i + 3] for i in range(len(tok) - 2))
            else:
                terms.append(tok)
        seen: set[str] = set()
        out: list[str] = []
        for t in terms:
            if t not in seen:
                seen.add(t)
                out.append(t)
        return out[:8]

    def _keyword_search(self, terms: list[str], limit: int) -> list[dict]:
        results: list[dict] = []
        seen: set[str] = set()
        cols = "m.role, m.content, m.ts, m.domain, m.importance, m.self_relevant"
        if self._has_fts:
            long_terms = [t for t in terms if len(t) >= 3]
            if long_terms:
                match = " OR ".join('"%s"' % t.replace('"', '""') for t in long_terms)
                try:
                    rows = self._conn.execute(
                        f"""
                        SELECT {cols}
                        FROM messages_fts f JOIN messages m ON m.id = f.rowid
                        WHERE messages_fts MATCH ? AND m.namespace = ?
                        ORDER BY rank LIMIT ?
                        """,
                        (match, self.namespace, limit),
                    ).fetchall()
                    for role, content, ts, domain, imp, sr in rows:
                        if content not in seen:
                            seen.add(content)
                            results.append({"role": role, "content": content, "ts": ts,
                                            "domain": domain, "importance": imp,
                                            "self_relevant": bool(sr)})
                except sqlite3.OperationalError:
                    pass

        if len(results) < limit:
            for term in terms:
                rows = self._conn.execute(
                    """
                    SELECT role, content, ts, domain, importance, self_relevant FROM messages
                    WHERE namespace = ? AND content LIKE ?
                    ORDER BY ts DESC LIMIT ?
                    """,
                    (self.namespace, f"%{term}%", limit),
                ).fetchall()
                for role, content, ts, domain, imp, sr in rows:
                    if content not in seen:
                        seen.add(content)
                        results.append({"role": role, "content": content, "ts": ts,
                                        "domain": domain, "importance": imp,
                                        "self_relevant": bool(sr)})
                    if len(results) >= limit:
                        break
                if len(results) >= limit:
                    break
        return results[:limit]

    def _vector_search(self, query: str, limit: int) -> list[dict]:
        if not self.embedder.available:
            return []
        qvecs = self.embedder.embed([query])
        if not qvecs:
            return []
        q = np.asarray(qvecs[0], dtype=np.float32)
        qnorm = float(np.linalg.norm(q)) + 1e-8
        rows = self._conn.execute(
            "SELECT id, role, content, ts, embedding, domain, importance, self_relevant "
            "FROM messages WHERE namespace = ? AND embedding IS NOT NULL "
            "ORDER BY ts DESC LIMIT 2000",
            (self.namespace,),
        ).fetchall()
        scored = []
        for _id, role, content, ts, blob, domain, imp, sr in rows:
            if not blob:
                continue
            vec = np.frombuffer(blob, dtype=np.float32)
            if vec.shape != q.shape:
                continue
            score = float(np.dot(vec, q) / ((np.linalg.norm(vec) * qnorm)))
            scored.append((score, role, content, ts, domain, imp, sr))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{"role": r, "content": c, "ts": t, "domain": d, "importance": i,
                 "self_relevant": bool(sr)} for _s, r, c, t, d, i, sr in scored[:limit]]

    def search(self, query: str, limit: int = 4, domain: str | None = None) -> list[dict]:
        """混合检索：关键词 + 向量，并按 重要性/自我相关/同域 加权。"""
        terms = self._terms(query)
        fetch = max(limit * 2, limit)
        with self._lock:
            keyword = self._keyword_search(terms, fetch) if terms else []
            vector = self._vector_search(query, fetch) if self.embedder.available else []

        merged: list[dict] = []
        seen: set[str] = set()
        for item in vector + keyword:
            if item["content"] not in seen:
                seen.add(item["content"])
                merged.append(item)

        def score(item: dict, rank: int) -> float:
            s = 1.0 - rank * 0.03
            s += float(item.get("importance") or 0) * 0.4
            if item.get("self_relevant"):
                s += 0.25
            if domain and item.get("domain") == domain:
                s += 0.2
            return s

        ranked = sorted(enumerate(merged), key=lambda kv: score(kv[1], kv[0]), reverse=True)
        return [item for _i, item in ranked[:limit]]

    def recent(self, limit: int = 10) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content, ts FROM messages WHERE namespace = ? ORDER BY ts DESC LIMIT ?",
                (self.namespace, limit),
            ).fetchall()
        return [{"role": r, "content": c, "ts": t} for r, c, t in reversed(rows)]

    def context(self, query: str, limit: int = 4, max_inject_chars: int = 1200,
                domain: str | None = None, max_chars: int | None = None) -> str:
        """把检索到的历史拼成一段可注入 prompt 的上下文；无结果返回空串。

        参数名与配置一致用 ``max_inject_chars``（同时兼容旧的 ``max_chars``）。
        """
        limit_chars = max_chars if max_chars is not None else max_inject_chars
        hits = self.search(query, limit=limit, domain=domain)
        if not hits:
            return ""
        lines = ["（以下是你记得的、和当前话题相关的过去对话）"]
        for h in hits:
            who = "观众" if h["role"] == "user" else "你"
            text = h["content"].strip().replace("\n", " ")
            lines.append(f"- {who}：{text[:200]}")
        text = "\n".join(lines)
        return text[:limit_chars]

    # ------------------------------------------------------------------ 维护
    def count(self) -> int:
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM messages WHERE namespace = ?", (self.namespace,)
            ).fetchone()[0]

    def clear(self) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM messages WHERE namespace = ?", (self.namespace,))

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
