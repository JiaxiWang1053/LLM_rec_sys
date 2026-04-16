from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass

from src.data.mind_loader import BehaviorRecord, NewsRecord, iter_behaviors


@dataclass(frozen=True)
class PopularityModel:
    click_counts: Counter[str]
    impression_counts: Counter[str]

    def score(self, news_id: str) -> float:
        # Smoothed CTR is more stable than raw clicks for sparse news ids.
        clicks = self.click_counts[news_id]
        impressions = self.impression_counts[news_id]
        return (clicks + 1.0) / (impressions + 2.0)


@dataclass(frozen=True)
class CategoryPreferenceModel:
    user_category_counts: dict[str, Counter[str]]
    global_category_counts: Counter[str]
    news: dict[str, NewsRecord]

    def score(self, user_id: str, news_id: str) -> float:
        record = self.news.get(news_id)
        if not record:
            return 0.0

        user_counts = self.user_category_counts.get(user_id)
        if user_counts:
            user_total = sum(user_counts.values())
            user_score = user_counts[record.category] / user_total if user_total else 0.0
        else:
            user_score = 0.0

        global_total = sum(self.global_category_counts.values())
        global_score = self.global_category_counts[record.category] / global_total if global_total else 0.0
        return user_score + 0.05 * global_score


def fit_popularity(behavior_path, news: dict[str, NewsRecord] | None = None) -> PopularityModel:
    click_counts: Counter[str] = Counter()
    impression_counts: Counter[str] = Counter()

    for behavior in iter_behaviors(behavior_path):
        for news_id, label in behavior.impressions:
            impression_counts[news_id] += 1
            if label == 1:
                click_counts[news_id] += 1

    return PopularityModel(click_counts=click_counts, impression_counts=impression_counts)


def fit_category_preference(behavior_path, news: dict[str, NewsRecord]) -> CategoryPreferenceModel:
    user_category_counts: dict[str, Counter[str]] = defaultdict(Counter)
    global_category_counts: Counter[str] = Counter()

    for behavior in iter_behaviors(behavior_path):
        for history_id in behavior.history:
            record = news.get(history_id)
            if not record:
                continue
            user_category_counts[behavior.user_id][record.category] += 1
            global_category_counts[record.category] += 1

    return CategoryPreferenceModel(
        user_category_counts=dict(user_category_counts),
        global_category_counts=global_category_counts,
        news=news,
    )


def random_score(impression_id: str, user_id: str, news_id: str, seed: int) -> float:
    text = f"{seed}:{impression_id}:{user_id}:{news_id}"
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big") / 2**64


def score_behavior_random(behavior: BehaviorRecord, seed: int) -> list[float]:
    return [random_score(behavior.impression_id, behavior.user_id, news_id, seed) for news_id, _ in behavior.impressions]


def score_behavior_popularity(behavior: BehaviorRecord, model: PopularityModel) -> list[float]:
    return [model.score(news_id) for news_id, _ in behavior.impressions]


def score_behavior_category(behavior: BehaviorRecord, model: CategoryPreferenceModel) -> list[float]:
    return [model.score(behavior.user_id, news_id) for news_id, _ in behavior.impressions]
