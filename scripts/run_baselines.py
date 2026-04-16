from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mind_loader import iter_behaviors, read_news  # noqa: E402
from src.evaluation.metrics import RankingMetrics, evaluate_impressions  # noqa: E402
from src.ranking.baselines import (  # noqa: E402
    fit_category_preference,
    fit_popularity,
    score_behavior_category,
    score_behavior_popularity,
    score_behavior_random,
)
from src.retrieval.bm25 import fit_bm25, score_behavior_bm25  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run simple offline baselines on MIND.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing MINDsmall_train and MINDsmall_dev.",
    )
    parser.add_argument("--variant", default="MINDsmall", help="Dataset variant prefix.")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic seed for random baseline.")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max dev impressions for quick checks. 0 means full dev set.",
    )
    parser.add_argument(
        "--bm25-history",
        type=int,
        default=10,
        help="Number of most recent clicked history items used as the BM25 query. 0 means all history.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_dir = args.data_dir / f"{args.variant}_train"
    dev_dir = args.data_dir / f"{args.variant}_dev"

    train_news = read_news(train_dir / "news.tsv")
    dev_news = read_news(dev_dir / "news.tsv")
    all_news = train_news | dev_news

    print(f"Dataset: {args.variant}")
    print(f"Train directory: {train_dir}")
    print(f"Dev directory: {dev_dir}")
    if args.limit:
        print(f"Dev impression limit: {args.limit:,}")
    print()

    fit_started = perf_counter()
    popularity_model = fit_popularity(train_dir / "behaviors.tsv", train_news)
    category_model = fit_category_preference(train_dir / "behaviors.tsv", all_news)
    bm25_model = fit_bm25(all_news)
    fit_seconds = perf_counter() - fit_started
    print(f"Fitted baselines in {fit_seconds:.2f}s")
    print(f"BM25 history items: {'all' if args.bm25_history == 0 else args.bm25_history}")
    print()

    results = [
        evaluate_model("Random", dev_dir / "behaviors.tsv", args.limit, lambda behavior: score_behavior_random(behavior, args.seed)),
        evaluate_model(
            "Popularity",
            dev_dir / "behaviors.tsv",
            args.limit,
            lambda behavior: score_behavior_popularity(behavior, popularity_model),
        ),
        evaluate_model(
            "CategoryPreference",
            dev_dir / "behaviors.tsv",
            args.limit,
            lambda behavior: score_behavior_category(behavior, category_model),
        ),
        evaluate_model(
            "BM25",
            dev_dir / "behaviors.tsv",
            args.limit,
            lambda behavior: score_behavior_bm25(
                behavior,
                bm25_model,
                all_news,
                recent_history=args.bm25_history,
            ),
        ),
    ]

    print_metrics_table(results)


def evaluate_model(name: str, behavior_path: Path, limit: int, scorer) -> tuple[str, RankingMetrics, float]:
    started = perf_counter()
    all_labels: list[list[int]] = []
    all_scores: list[list[float]] = []

    for index, behavior in enumerate(iter_behaviors(behavior_path), start=1):
        labels = [label for _, label in behavior.impressions]
        scores = scorer(behavior)
        all_labels.append(labels)
        all_scores.append(scores)

        if limit and index >= limit:
            break

    metrics = evaluate_impressions(all_labels, all_scores)
    elapsed_seconds = perf_counter() - started
    return name, metrics, elapsed_seconds


def print_metrics_table(results: list[tuple[str, RankingMetrics, float]]) -> None:
    print("Offline ranking metrics")
    print("-----------------------")
    print(
        f"{'Model':<22} {'Impressions':>12} {'AUC':>8} {'MRR':>8} "
        f"{'nDCG@5':>8} {'nDCG@10':>9} {'Time(s)':>8}"
    )
    for name, metrics, elapsed_seconds in results:
        print(
            f"{name:<22} {metrics.impressions:>12,} {metrics.auc:>8.4f} "
            f"{metrics.mrr:>8.4f} {metrics.ndcg_at_5:>8.4f} "
            f"{metrics.ndcg_at_10:>9.4f} {elapsed_seconds:>8.2f}"
        )


if __name__ == "__main__":
    main()
