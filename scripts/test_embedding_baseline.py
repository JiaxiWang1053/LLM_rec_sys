from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mind_loader import iter_behaviors, read_news  # noqa: E402
from src.evaluation.metrics import evaluate_impressions  # noqa: E402
from src.llm.openai_embeddings import OpenAIEmbeddingClient  # noqa: E402
from src.retrieval.embedding import EmbeddingModel, news_text, score_behavior_embedding  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tiny OpenAI embedding baseline feasibility test.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing MINDsmall_train and MINDsmall_dev.",
    )
    parser.add_argument("--variant", default="MINDsmall", help="Dataset variant prefix.")
    parser.add_argument("--max-impressions", type=int, default=3, help="Tiny dev impression count to test.")
    parser.add_argument("--history", type=int, default=3, help="Recent history size for the test query vector.")
    parser.add_argument("--model", default="text-embedding-3-small", help="OpenAI embedding model.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_dir = args.data_dir / f"{args.variant}_train"
    dev_dir = args.data_dir / f"{args.variant}_dev"

    news = read_news(train_dir / "news.tsv") | read_news(dev_dir / "news.tsv")
    behaviors = take_behaviors(dev_dir / "behaviors.tsv", args.max_impressions)
    required_news_ids = collect_required_news_ids(behaviors, args.history)
    embeddable_news_ids = [news_id for news_id in required_news_ids if news_id in news]
    texts = [news_text(news[news_id]) for news_id in embeddable_news_ids]

    print(f"Dataset: {args.variant}")
    print(f"Embedding model: {args.model}")
    print(f"Test impressions: {len(behaviors)}")
    print(f"Recent history items: {args.history}")
    print(f"Unique news embedded: {len(texts)}")

    client = OpenAIEmbeddingClient(model=args.model)
    response = client.embed_texts(texts)
    vectors = dict(zip(embeddable_news_ids, response.vectors))
    embedding_model = EmbeddingModel(vectors=vectors)

    all_labels: list[list[int]] = []
    all_scores: list[list[float]] = []
    for behavior in behaviors:
        all_labels.append([label for _, label in behavior.impressions])
        all_scores.append(score_behavior_embedding(behavior, embedding_model, recent_history=args.history))

    metrics = evaluate_impressions(all_labels, all_scores)
    print()
    print("Embedding API check")
    print("-------------------")
    print(f"returned model: {response.model}")
    print(f"embedding dimension: {len(response.vectors[0]) if response.vectors else 0}")
    print(f"prompt tokens: {response.prompt_tokens}")
    print(f"total tokens: {response.total_tokens}")
    print()
    print("Tiny feasibility metrics")
    print("------------------------")
    print(f"impressions: {metrics.impressions}")
    print(f"AUC: {metrics.auc:.4f}")
    print(f"MRR: {metrics.mrr:.4f}")
    print(f"nDCG@5: {metrics.ndcg_at_5:.4f}")
    print(f"nDCG@10: {metrics.ndcg_at_10:.4f}")


def take_behaviors(path: Path, limit: int):
    behaviors = []
    for behavior in iter_behaviors(path):
        behaviors.append(behavior)
        if len(behaviors) >= limit:
            break
    return behaviors


def collect_required_news_ids(behaviors, recent_history: int) -> list[str]:
    ordered_ids: list[str] = []
    seen: set[str] = set()

    for behavior in behaviors:
        history_ids = behavior.history[-recent_history:] if recent_history > 0 else behavior.history
        candidate_ids = [news_id for news_id, _ in behavior.impressions]
        for news_id in [*history_ids, *candidate_ids]:
            if news_id not in seen:
                seen.add(news_id)
                ordered_ids.append(news_id)

    return ordered_ids


if __name__ == "__main__":
    main()
