from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mind_loader import (  # noqa: E402
    category_counts,
    first_behavior,
    missing_news_references,
    read_news,
    subcategory_counts,
    summarize_behaviors,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect local MIND dataset files.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing MINDsmall_train and MINDsmall_dev.",
    )
    parser.add_argument(
        "--variant",
        default="MINDsmall",
        help="Dataset variant prefix, for example MINDsmall or MINDlarge.",
    )
    parser.add_argument("--top-n", type=int, default=10, help="Number of top categories to print.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_dir = args.data_dir / f"{args.variant}_train"
    dev_dir = args.data_dir / f"{args.variant}_dev"

    train_news_path = train_dir / "news.tsv"
    train_behaviors_path = train_dir / "behaviors.tsv"
    dev_news_path = dev_dir / "news.tsv"
    dev_behaviors_path = dev_dir / "behaviors.tsv"

    ensure_exists(train_news_path, train_behaviors_path, dev_news_path, dev_behaviors_path)

    print(f"Dataset: {args.variant}")
    print(f"Data directory: {args.data_dir}")
    print()

    train_news = read_news(train_news_path)
    dev_news = read_news(dev_news_path)
    all_news_ids = set(train_news) | set(dev_news)

    print_news_summary("Train news", train_news, args.top_n)
    print_news_summary("Dev news", dev_news, args.top_n)

    train_stats = summarize_behaviors(train_behaviors_path)
    dev_stats = summarize_behaviors(dev_behaviors_path)

    print_behavior_summary("Train behaviors", train_stats)
    print_behavior_summary("Dev behaviors", dev_stats)

    print_sample_behavior("Sample train behavior", train_behaviors_path, train_news)
    print_reference_check("Train reference check", train_behaviors_path, all_news_ids)
    print_reference_check("Dev reference check", dev_behaviors_path, all_news_ids)


def ensure_exists(*paths: Path) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        joined = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Missing required MIND files:\n{joined}")


def print_news_summary(name: str, news: dict, top_n: int) -> None:
    categories = category_counts(news)
    subcategories = subcategory_counts(news)

    print(name)
    print("-" * len(name))
    print(f"rows: {len(news):,}")
    print(f"categories: {len(categories):,}")
    print(f"subcategories: {len(subcategories):,}")
    print("top categories:")
    for category, count in categories.most_common(top_n):
        print(f"  {category}: {count:,}")
    print("top subcategories:")
    for subcategory, count in subcategories.most_common(top_n):
        print(f"  {subcategory}: {count:,}")
    print()


def print_behavior_summary(name: str, stats) -> None:
    print(name)
    print("-" * len(name))
    print(f"rows: {stats.row_count:,}")
    print(f"users: {stats.user_count:,}")
    print(f"avg history length: {stats.avg_history_length:.2f}")
    print(f"empty histories: {stats.empty_history_count:,}")
    print(f"avg candidates per impression: {stats.avg_candidates_per_impression:.2f}")
    print(f"candidate labels: {stats.candidate_count:,}")
    print(f"clicked labels: {stats.clicked_count:,}")
    print(f"click ratio: {stats.click_ratio:.4f}")
    print()


def print_sample_behavior(name: str, behavior_path: Path, news: dict) -> None:
    behavior = first_behavior(behavior_path)
    clicked = [news_id for news_id, label in behavior.impressions if label == 1]
    non_clicked = [news_id for news_id, label in behavior.impressions if label == 0]

    print(name)
    print("-" * len(name))
    print(f"impression_id: {behavior.impression_id}")
    print(f"user_id: {behavior.user_id}")
    print(f"time: {behavior.time}")
    print(f"history length: {len(behavior.history)}")
    print(f"candidate count: {len(behavior.impressions)}")
    print(f"clicked candidates: {clicked}")
    print(f"non-clicked candidates: {non_clicked[:5]}")

    if behavior.history:
        history_id = behavior.history[0]
        record = news.get(history_id)
        if record:
            print("first history item:")
            print(f"  {record.news_id} | {record.category}/{record.subcategory} | {record.title}")

    if clicked:
        clicked_id = clicked[0]
        record = news.get(clicked_id)
        if record:
            print("first clicked candidate:")
            print(f"  {record.news_id} | {record.category}/{record.subcategory} | {record.title}")
    print()


def print_reference_check(name: str, behavior_path: Path, news_ids: set[str]) -> None:
    missing = missing_news_references(behavior_path, news_ids)

    print(name)
    print("-" * len(name))
    if missing:
        print(f"missing referenced news ids, first {len(missing)}: {', '.join(missing)}")
    else:
        print("all sampled behavior references exist in train/dev news tables")
    print()


if __name__ == "__main__":
    main()
