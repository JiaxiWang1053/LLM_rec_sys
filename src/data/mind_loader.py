from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Iterable


NEWS_COLUMNS = (
    "news_id",
    "category",
    "subcategory",
    "title",
    "abstract",
    "url",
    "title_entities",
    "abstract_entities",
)

BEHAVIOR_COLUMNS = (
    "impression_id",
    "user_id",
    "time",
    "history",
    "impressions",
)


@dataclass(frozen=True)
class NewsRecord:
    news_id: str
    category: str
    subcategory: str
    title: str
    abstract: str
    url: str
    title_entities: str
    abstract_entities: str


@dataclass(frozen=True)
class BehaviorRecord:
    impression_id: str
    user_id: str
    time: str
    history: tuple[str, ...]
    impressions: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class BehaviorStats:
    row_count: int
    user_count: int
    avg_history_length: float
    avg_candidates_per_impression: float
    clicked_count: int
    candidate_count: int
    click_ratio: float
    empty_history_count: int


def read_news(path: Path) -> dict[str, NewsRecord]:
    records: dict[str, NewsRecord] = {}
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.rstrip("\n").split("\t")
            if len(parts) != len(NEWS_COLUMNS):
                raise ValueError(
                    f"{path} line {line_number} has {len(parts)} columns; "
                    f"expected {len(NEWS_COLUMNS)}."
                )
            record = NewsRecord(*parts)
            records[record.news_id] = record
    return records


def iter_behaviors(path: Path) -> Iterable[BehaviorRecord]:
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.rstrip("\n").split("\t")
            if len(parts) != len(BEHAVIOR_COLUMNS):
                raise ValueError(
                    f"{path} line {line_number} has {len(parts)} columns; "
                    f"expected {len(BEHAVIOR_COLUMNS)}."
                )

            impression_id, user_id, timestamp, history_text, impressions_text = parts
            history = tuple(token for token in history_text.split() if token)
            impressions = tuple(parse_impression(token, path, line_number) for token in impressions_text.split())

            yield BehaviorRecord(
                impression_id=impression_id,
                user_id=user_id,
                time=timestamp,
                history=history,
                impressions=impressions,
            )


def parse_impression(token: str, path: Path, line_number: int) -> tuple[str, int]:
    try:
        news_id, label_text = token.rsplit("-", 1)
        label = int(label_text)
    except ValueError as exc:
        raise ValueError(f"{path} line {line_number} has invalid impression token: {token}") from exc

    if label not in {0, 1}:
        raise ValueError(f"{path} line {line_number} has non-binary label: {token}")

    return news_id, label


def summarize_behaviors(path: Path) -> BehaviorStats:
    users: set[str] = set()
    history_lengths: list[int] = []
    candidate_lengths: list[int] = []
    clicked_count = 0
    candidate_count = 0
    empty_history_count = 0
    row_count = 0

    for behavior in iter_behaviors(path):
        row_count += 1
        users.add(behavior.user_id)
        history_len = len(behavior.history)
        candidate_len = len(behavior.impressions)
        history_lengths.append(history_len)
        candidate_lengths.append(candidate_len)
        empty_history_count += int(history_len == 0)

        labels = [label for _, label in behavior.impressions]
        clicked_count += sum(labels)
        candidate_count += len(labels)

    click_ratio = clicked_count / candidate_count if candidate_count else 0.0
    return BehaviorStats(
        row_count=row_count,
        user_count=len(users),
        avg_history_length=mean(history_lengths) if history_lengths else 0.0,
        avg_candidates_per_impression=mean(candidate_lengths) if candidate_lengths else 0.0,
        clicked_count=clicked_count,
        candidate_count=candidate_count,
        click_ratio=click_ratio,
        empty_history_count=empty_history_count,
    )


def category_counts(news: dict[str, NewsRecord]) -> Counter[str]:
    return Counter(record.category for record in news.values())


def subcategory_counts(news: dict[str, NewsRecord]) -> Counter[str]:
    return Counter(record.subcategory for record in news.values())


def missing_news_references(behavior_path: Path, news_ids: set[str], limit: int = 10) -> list[str]:
    missing: list[str] = []
    seen_missing: set[str] = set()

    for behavior in iter_behaviors(behavior_path):
        referenced_ids = set(behavior.history)
        referenced_ids.update(news_id for news_id, _ in behavior.impressions)
        for news_id in referenced_ids:
            if news_id not in news_ids and news_id not in seen_missing:
                seen_missing.add(news_id)
                missing.append(news_id)
                if len(missing) >= limit:
                    return missing

    return missing


def first_behavior(path: Path) -> BehaviorRecord:
    return next(iter_behaviors(path))
