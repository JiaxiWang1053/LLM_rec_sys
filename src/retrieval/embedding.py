from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from src.data.mind_loader import BehaviorRecord, NewsRecord


class EmbeddingScoringMode(str, Enum):
    MEAN = "mean"
    RECENCY_WEIGHTED_MEAN = "recency_weighted_mean"
    MAX_SIM = "max_sim"
    RECENCY_WEIGHTED_MAX_SIM = "recency_weighted_max_sim"


@dataclass(frozen=True)
class EmbeddingModel:
    vectors: dict[str, list[float]]

    def score(self, user_vector: list[float], news_id: str) -> float:
        candidate_vector = self.vectors.get(news_id)
        if not candidate_vector:
            return 0.0
        return cosine_similarity(user_vector, candidate_vector)


def score_behavior_embedding(
    behavior: BehaviorRecord,
    model: EmbeddingModel,
    recent_history: int = 10,
    mode: EmbeddingScoringMode = EmbeddingScoringMode.MEAN,
    recency_alpha: float = 0.85,
) -> list[float]:
    history_vectors = user_history_vectors(behavior, model, recent_history)
    if mode == EmbeddingScoringMode.MEAN:
        return score_by_mean_pooling(behavior, model, history_vectors)
    if mode == EmbeddingScoringMode.RECENCY_WEIGHTED_MEAN:
        return score_by_recency_weighted_mean(behavior, model, history_vectors, recency_alpha)
    if mode == EmbeddingScoringMode.MAX_SIM:
        return score_by_max_sim(behavior, model, history_vectors)
    if mode == EmbeddingScoringMode.RECENCY_WEIGHTED_MAX_SIM:
        return score_by_recency_weighted_max_sim(behavior, model, history_vectors, recency_alpha)

    raise ValueError(f"Unsupported embedding scoring mode: {mode}")


def user_history_vector(behavior: BehaviorRecord, model: EmbeddingModel, recent_history: int) -> list[float]:
    return mean_vector(user_history_vectors(behavior, model, recent_history))


def user_history_vectors(
    behavior: BehaviorRecord,
    model: EmbeddingModel,
    recent_history: int,
) -> list[list[float]]:
    history_ids = behavior.history[-recent_history:] if recent_history > 0 else behavior.history
    return [model.vectors[news_id] for news_id in history_ids if news_id in model.vectors]


def score_by_mean_pooling(
    behavior: BehaviorRecord,
    model: EmbeddingModel,
    history_vectors: list[list[float]],
) -> list[float]:
    user_vector = mean_vector(history_vectors)
    return [model.score(user_vector, news_id) for news_id, _ in behavior.impressions]


def score_by_recency_weighted_mean(
    behavior: BehaviorRecord,
    model: EmbeddingModel,
    history_vectors: list[list[float]],
    recency_alpha: float,
) -> list[float]:
    user_vector = weighted_mean_vector(history_vectors, recency_weights(len(history_vectors), recency_alpha))
    return [model.score(user_vector, news_id) for news_id, _ in behavior.impressions]


def score_by_max_sim(
    behavior: BehaviorRecord,
    model: EmbeddingModel,
    history_vectors: list[list[float]],
) -> list[float]:
    return [
        max_similarity(history_vectors, model.vectors.get(news_id))
        for news_id, _ in behavior.impressions
    ]


def score_by_recency_weighted_max_sim(
    behavior: BehaviorRecord,
    model: EmbeddingModel,
    history_vectors: list[list[float]],
    recency_alpha: float,
) -> list[float]:
    weights = recency_weights(len(history_vectors), recency_alpha)
    return [
        recency_weighted_max_similarity(history_vectors, weights, model.vectors.get(news_id))
        for news_id, _ in behavior.impressions
    ]


def mean_vector(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []

    dimension = len(vectors[0])
    sums = [0.0] * dimension
    for vector in vectors:
        if len(vector) != dimension:
            raise ValueError("All vectors must have the same dimension.")
        for index, value in enumerate(vector):
            sums[index] += value

    return [value / len(vectors) for value in sums]


def weighted_mean_vector(vectors: list[list[float]], weights: list[float]) -> list[float]:
    if not vectors:
        return []
    if len(vectors) != len(weights):
        raise ValueError("vectors and weights must have the same length.")

    dimension = len(vectors[0])
    sums = [0.0] * dimension
    weight_sum = sum(weights)
    if weight_sum == 0.0:
        return []

    for vector, weight in zip(vectors, weights):
        if len(vector) != dimension:
            raise ValueError("All vectors must have the same dimension.")
        for index, value in enumerate(vector):
            sums[index] += value * weight

    return [value / weight_sum for value in sums]


def recency_weights(count: int, alpha: float) -> list[float]:
    if count <= 0:
        return []
    if not 0.0 < alpha <= 1.0:
        raise ValueError("recency_alpha must be in the range (0, 1].")

    # history_vectors are oldest -> newest, so newer clicks receive larger weights.
    return [alpha ** distance_from_newest for distance_from_newest in range(count - 1, -1, -1)]


def max_similarity(history_vectors: list[list[float]], candidate_vector: list[float] | None) -> float:
    if not history_vectors or not candidate_vector:
        return 0.0
    return max(cosine_similarity(history_vector, candidate_vector) for history_vector in history_vectors)


def recency_weighted_max_similarity(
    history_vectors: list[list[float]],
    weights: list[float],
    candidate_vector: list[float] | None,
) -> float:
    if not history_vectors or not candidate_vector:
        return 0.0
    if len(history_vectors) != len(weights):
        raise ValueError("history_vectors and weights must have the same length.")

    return max(
        weight * cosine_similarity(history_vector, candidate_vector)
        for history_vector, weight in zip(history_vectors, weights)
    )


def normalize_vectors(vectors: dict[str, list[float]]) -> dict[str, list[float]]:
    return {news_id: normalize_vector(vector) for news_id, vector in vectors.items()}


def normalize_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0

    dot = sum(left_value * right_value for left_value, right_value in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def news_text(record: NewsRecord) -> str:
    return f"{record.title} {record.abstract}".strip()
