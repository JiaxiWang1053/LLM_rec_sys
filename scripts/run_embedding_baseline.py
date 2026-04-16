from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mind_loader import iter_behaviors, read_news  # noqa: E402
from src.evaluation.metrics import auc_score, has_both_classes, mrr_score, ndcg_score  # noqa: E402
from src.llm.openai_embeddings import OpenAIEmbeddingClient  # noqa: E402
from src.retrieval.embedding import (  # noqa: E402
    EmbeddingModel,
    EmbeddingScoringMode,
    news_text,
    normalize_vectors,
    score_behavior_embedding,
)
from src.retrieval.embedding_cache import SQLiteEmbeddingCache  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OpenAI embedding similarity baseline on MIND.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing MINDsmall_train and MINDsmall_dev.",
    )
    parser.add_argument("--variant", default="MINDsmall", help="Dataset variant prefix.")
    parser.add_argument("--model", default="text-embedding-3-small", help="OpenAI embedding model.")
    parser.add_argument("--history", type=int, default=10, help="Recent clicked history size. 0 means all history.")
    parser.add_argument(
        "--recency-alpha",
        type=float,
        default=0.85,
        help="Exponential recency decay for weighted modes. Newest history item gets weight 1.0.",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="OpenAI embedding batch size.")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max dev impressions for evaluation. 0 means full dev set.",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=PROJECT_ROOT / "cache" / "embeddings" / "mind_embeddings.sqlite",
        help="SQLite cache path.",
    )
    parser.add_argument(
        "--embedding-limit",
        type=int,
        default=0,
        help="Optional max news texts to embed/load for smoke tests. 0 means all news.",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=500,
        help="Print evaluation progress every N impressions. 0 disables progress logs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_dir = args.data_dir / f"{args.variant}_train"
    dev_dir = args.data_dir / f"{args.variant}_dev"

    print(f"Dataset: {args.variant}", flush=True)
    print(f"Embedding model: {args.model}", flush=True)
    print(f"History items: {'all' if args.history == 0 else args.history}", flush=True)
    print(f"Recency alpha: {args.recency_alpha}", flush=True)
    print(f"Cache path: {args.cache_path}", flush=True)
    if args.limit:
        print(f"Evaluation limit: {args.limit:,}", flush=True)
    print(flush=True)

    news = read_news(train_dir / "news.tsv") | read_news(dev_dir / "news.tsv")
    news_texts = {news_id: news_text(record) for news_id, record in news.items()}
    if args.embedding_limit:
        news_texts = dict(list(news_texts.items())[: args.embedding_limit])

    cache = SQLiteEmbeddingCache(args.cache_path)
    try:
        ensure_embeddings(cache, args.model, news_texts, args.batch_size)
        vectors = load_cached_vectors(cache, args.model, news_texts)
    finally:
        cache.close()

    evaluate_embedding_baseline(
        dev_dir / "behaviors.tsv",
        vectors,
        args.history,
        args.recency_alpha,
        args.limit,
        args.progress_interval,
    )


def ensure_embeddings(
    cache: SQLiteEmbeddingCache,
    model: str,
    news_texts: dict[str, str],
    batch_size: int,
) -> None:
    missing_ids = cache.missing_ids(model, news_texts)
    print(f"News texts: {len(news_texts):,}", flush=True)
    print(f"Missing embeddings: {len(missing_ids):,}", flush=True)
    if not missing_ids:
        print("Embedding cache is complete.", flush=True)
        print(flush=True)
        return

    client = OpenAIEmbeddingClient(model=model)
    started = perf_counter()
    total_tokens = 0

    for batch_start in range(0, len(missing_ids), batch_size):
        batch_ids = missing_ids[batch_start : batch_start + batch_size]
        texts = [news_texts[news_id] for news_id in batch_ids]
        response = client.embed_texts(texts)
        if len(response.vectors) != len(batch_ids):
            raise RuntimeError(
                f"Embedding count mismatch: got {len(response.vectors)}, expected {len(batch_ids)}"
            )

        prompt_tokens_per_item = response.prompt_tokens // len(batch_ids) if batch_ids else 0
        rows = [
            (news_id, text, vector, prompt_tokens_per_item)
            for news_id, text, vector in zip(batch_ids, texts, response.vectors)
        ]
        cache.upsert_many(model, rows)
        total_tokens += response.prompt_tokens

        completed = min(batch_start + len(batch_ids), len(missing_ids))
        elapsed = perf_counter() - started
        rate = completed / elapsed if elapsed > 0 else 0.0
        print(
            f"Embedded {completed:,}/{len(missing_ids):,} missing "
            f"({completed / len(missing_ids):.1%}), tokens={total_tokens:,}, rate={rate:.1f} news/s",
            flush=True,
        )

    print(flush=True)


def load_cached_vectors(
    cache: SQLiteEmbeddingCache,
    model: str,
    news_texts: dict[str, str],
) -> dict[str, list[float]]:
    started = perf_counter()
    vectors = cache.load_vectors(model, news_texts)
    elapsed = perf_counter() - started
    print(f"Loaded vectors: {len(vectors):,} in {elapsed:.2f}s", flush=True)
    started = perf_counter()
    vectors = normalize_vectors(vectors)
    elapsed = perf_counter() - started
    print(f"Normalized vectors: {len(vectors):,} in {elapsed:.2f}s", flush=True)
    print(flush=True)
    return vectors


def evaluate_embedding_baseline(
    behavior_path: Path,
    vectors: dict[str, list[float]],
    history: int,
    recency_alpha: float,
    limit: int,
    progress_interval: int,
) -> None:
    model = EmbeddingModel(vectors=vectors)
    modes = [
        ("EmbeddingMean", EmbeddingScoringMode.MEAN),
        ("RecencyWeightedMean", EmbeddingScoringMode.RECENCY_WEIGHTED_MEAN),
        ("HistoryMaxSim", EmbeddingScoringMode.MAX_SIM),
        ("RecencyWeightedMaxSim", EmbeddingScoringMode.RECENCY_WEIGHTED_MAX_SIM),
    ]
    target = f"{limit:,}" if limit else "all"
    mode_names = ", ".join(name for name, _ in modes)
    print(f"Starting evaluation: target={target} impressions, modes={mode_names}", flush=True)
    print(flush=True)

    results = []
    for name, mode in modes:
        results.append(
            evaluate_one_mode(
                name=name,
                mode=mode,
                behavior_path=behavior_path,
                model=model,
                history=history,
                recency_alpha=recency_alpha,
                limit=limit,
                progress_interval=progress_interval,
            )
        )

    total_elapsed = sum(result["elapsed"] for result in results)
    print("Embedding baseline metrics", flush=True)
    print("--------------------------", flush=True)
    print(
        f"{'Model':<22} {'Impressions':>12} {'AUC':>8} {'MRR':>8} "
        f"{'nDCG@5':>8} {'nDCG@10':>9} {'Time(s)':>8}",
        flush=True,
    )
    for result in results:
        print(
            f"{result['name']:<22} {result['impressions']:>12,} {result['auc']:>8.4f} "
            f"{result['mrr']:>8.4f} {result['ndcg_at_5']:>8.4f} "
            f"{result['ndcg_at_10']:>9.4f} {result['elapsed']:>8.2f}",
            flush=True,
        )
    print(f"Total evaluation time: {total_elapsed:.2f}s", flush=True)


def evaluate_one_mode(
    name: str,
    mode: EmbeddingScoringMode,
    behavior_path: Path,
    model: EmbeddingModel,
    history: int,
    recency_alpha: float,
    limit: int,
    progress_interval: int,
) -> dict:
    started = perf_counter()
    impression_count = 0
    auc_sum = 0.0
    auc_count = 0
    mrr_sum = 0.0
    ndcg5_sum = 0.0
    ndcg10_sum = 0.0

    print(f"Evaluating mode: {name}", flush=True)
    for index, behavior in enumerate(iter_behaviors(behavior_path), start=1):
        labels = [label for _, label in behavior.impressions]
        scores = score_behavior_embedding(
            behavior,
            model,
            recent_history=history,
            mode=mode,
            recency_alpha=recency_alpha,
        )

        impression_count += 1
        if has_both_classes(labels):
            auc_sum += auc_score(labels, scores)
            auc_count += 1
        mrr_sum += mrr_score(labels, scores)
        ndcg5_sum += ndcg_score(labels, scores, k=5)
        ndcg10_sum += ndcg_score(labels, scores, k=10)

        if progress_interval and index % progress_interval == 0:
            elapsed = perf_counter() - started
            rate = index / elapsed if elapsed > 0 else 0.0
            print(
                f"  {name}: {index:,} impressions in {elapsed:.2f}s "
                f"({rate:.1f} impressions/s)",
                flush=True,
            )

        if limit and index >= limit:
            break

    elapsed = perf_counter() - started
    print(f"Finished mode: {name} in {elapsed:.2f}s", flush=True)
    print(flush=True)

    return {
        "name": name,
        "impressions": impression_count,
        "auc": auc_sum / auc_count if auc_count else 0.0,
        "mrr": mrr_sum / impression_count if impression_count else 0.0,
        "ndcg_at_5": ndcg5_sum / impression_count if impression_count else 0.0,
        "ndcg_at_10": ndcg10_sum / impression_count if impression_count else 0.0,
        "elapsed": elapsed,
    }


if __name__ == "__main__":
    main()
