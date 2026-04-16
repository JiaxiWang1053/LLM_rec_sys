from __future__ import annotations

from dataclasses import dataclass
from math import log2


@dataclass(frozen=True)
class RankingMetrics:
    impressions: int
    auc: float
    mrr: float
    ndcg_at_5: float
    ndcg_at_10: float


def evaluate_impressions(all_labels: list[list[int]], all_scores: list[list[float]]) -> RankingMetrics:
    if len(all_labels) != len(all_scores):
        raise ValueError("all_labels and all_scores must have the same length.")

    auc_values: list[float] = []
    mrr_values: list[float] = []
    ndcg5_values: list[float] = []
    ndcg10_values: list[float] = []

    for labels, scores in zip(all_labels, all_scores):
        if len(labels) != len(scores):
            raise ValueError("Each labels list must match its scores list.")
        if not labels:
            continue

        if has_both_classes(labels):
            auc_values.append(auc_score(labels, scores))

        mrr_values.append(mrr_score(labels, scores))
        ndcg5_values.append(ndcg_score(labels, scores, k=5))
        ndcg10_values.append(ndcg_score(labels, scores, k=10))

    return RankingMetrics(
        impressions=len(mrr_values),
        auc=mean_or_zero(auc_values),
        mrr=mean_or_zero(mrr_values),
        ndcg_at_5=mean_or_zero(ndcg5_values),
        ndcg_at_10=mean_or_zero(ndcg10_values),
    )


def has_both_classes(labels: list[int]) -> bool:
    return any(label == 1 for label in labels) and any(label == 0 for label in labels)


def auc_score(labels: list[int], scores: list[float]) -> float:
    positives = [score for label, score in zip(labels, scores) if label == 1]
    negatives = [score for label, score in zip(labels, scores) if label == 0]
    if not positives or not negatives:
        return 0.0

    wins = 0.0
    total = len(positives) * len(negatives)
    for positive_score in positives:
        for negative_score in negatives:
            if positive_score > negative_score:
                wins += 1.0
            elif positive_score == negative_score:
                wins += 0.5
    return wins / total


def mrr_score(labels: list[int], scores: list[float]) -> float:
    ranked = sorted(zip(labels, scores), key=lambda item: item[1], reverse=True)
    for index, (label, _) in enumerate(ranked, start=1):
        if label == 1:
            return 1.0 / index
    return 0.0


def ndcg_score(labels: list[int], scores: list[float], k: int) -> float:
    ranked_labels = [label for label, _ in sorted(zip(labels, scores), key=lambda item: item[1], reverse=True)]
    dcg = discounted_gain(ranked_labels[:k])
    ideal_dcg = discounted_gain(sorted(labels, reverse=True)[:k])
    if ideal_dcg == 0:
        return 0.0
    return dcg / ideal_dcg


def discounted_gain(labels: list[int]) -> float:
    return sum(label / log2(rank + 1) for rank, label in enumerate(labels, start=1))


def mean_or_zero(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)
