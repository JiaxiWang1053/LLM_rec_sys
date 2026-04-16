from __future__ import annotations

import hashlib
import sqlite3
from array import array
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CachedEmbedding:
    news_id: str
    vector: list[float]


class SQLiteEmbeddingCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                model TEXT NOT NULL,
                news_id TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                dimension INTEGER NOT NULL,
                vector BLOB NOT NULL,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (model, news_id, text_hash)
            )
            """
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def text_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def has(self, model: str, news_id: str, text: str) -> bool:
        cursor = self.connection.execute(
            "SELECT 1 FROM embeddings WHERE model = ? AND news_id = ? AND text_hash = ? LIMIT 1",
            (model, news_id, self.text_hash(text)),
        )
        return cursor.fetchone() is not None

    def missing_ids(self, model: str, news_texts: dict[str, str]) -> list[str]:
        return [news_id for news_id, text in news_texts.items() if not self.has(model, news_id, text)]

    def upsert_many(
        self,
        model: str,
        rows: list[tuple[str, str, list[float], int]],
    ) -> None:
        payload = []
        for news_id, text, vector, prompt_tokens in rows:
            values = array("f", vector)
            payload.append(
                (
                    model,
                    news_id,
                    self.text_hash(text),
                    len(vector),
                    values.tobytes(),
                    prompt_tokens,
                )
            )

        self.connection.executemany(
            """
            INSERT OR REPLACE INTO embeddings
                (model, news_id, text_hash, dimension, vector, prompt_tokens)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        self.connection.commit()

    def load_vectors(self, model: str, news_texts: dict[str, str]) -> dict[str, list[float]]:
        vectors: dict[str, list[float]] = {}
        for news_id, text in news_texts.items():
            cursor = self.connection.execute(
                """
                SELECT vector FROM embeddings
                WHERE model = ? AND news_id = ? AND text_hash = ?
                """,
                (model, news_id, self.text_hash(text)),
            )
            row = cursor.fetchone()
            if not row:
                continue
            values = array("f")
            values.frombytes(row[0])
            vectors[news_id] = list(values)
        return vectors
