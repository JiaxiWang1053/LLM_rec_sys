from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CachedProfile:
    cache_key: str
    profile: dict[str, Any]
    raw_response: str


class SQLiteProfileCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS profiles (
                cache_key TEXT PRIMARY KEY,
                prompt_version TEXT NOT NULL,
                model TEXT NOT NULL,
                history_key TEXT NOT NULL,
                profile_json TEXT NOT NULL,
                raw_response TEXT NOT NULL,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def get(self, cache_key: str) -> CachedProfile | None:
        cursor = self.connection.execute(
            "SELECT profile_json, raw_response FROM profiles WHERE cache_key = ?",
            (cache_key,),
        )
        row = cursor.fetchone()
        if not row:
            return None
        return CachedProfile(cache_key=cache_key, profile=json.loads(row[0]), raw_response=row[1])

    def upsert(
        self,
        cache_key: str,
        prompt_version: str,
        model: str,
        history_key: str,
        profile: dict[str, Any],
        raw_response: str,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
    ) -> None:
        self.connection.execute(
            """
            INSERT OR REPLACE INTO profiles (
                cache_key, prompt_version, model, history_key, profile_json, raw_response,
                input_tokens, output_tokens, total_tokens
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                prompt_version,
                model,
                history_key,
                json.dumps(profile, ensure_ascii=True, sort_keys=True),
                raw_response,
                input_tokens,
                output_tokens,
                total_tokens,
            ),
        )
        self.connection.commit()


def build_history_key(history_ids: tuple[str, ...], max_history: int) -> str:
    selected_ids = history_ids[-max_history:] if max_history > 0 else history_ids
    return "|".join(selected_ids)


def build_profile_cache_key(prompt_version: str, model: str, history_key: str) -> str:
    text = f"{prompt_version}|{model}|{history_key}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
