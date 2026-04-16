from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mind_loader import BehaviorRecord, iter_behaviors, read_news  # noqa: E402
from src.evaluation.metrics import evaluate_impressions  # noqa: E402
from src.llm.openai_embeddings import OpenAIEmbeddingClient  # noqa: E402
from src.llm.openai_responses import OpenAIResponsesClient  # noqa: E402
from src.llm.profile_cache import (  # noqa: E402
    SQLiteProfileCache,
    build_history_key,
    build_profile_cache_key,
)
from src.llm.profile_prompt import PROFILE_PROMPT_VERSION, build_profile_prompt  # noqa: E402
from src.llm.user_profile import ParsedUserProfile, parse_user_profile  # noqa: E402
from src.retrieval.embedding import (  # noqa: E402
    EmbeddingModel,
    EmbeddingScoringMode,
    news_text,
    normalize_vector,
    normalize_vectors,
    score_behavior_embedding,
)
from src.retrieval.embedding_cache import SQLiteEmbeddingCache  # noqa: E402


PROFILE_EMBEDDING_PREFIX = "profile:"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a small-sample LLM profile embedding baseline on MIND.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing MINDsmall_train and MINDsmall_dev.",
    )
    parser.add_argument("--variant", default="MINDsmall", help="Dataset variant prefix.")
    parser.add_argument("--split", choices=["train", "dev"], default="dev", help="Behavior split to evaluate.")
    parser.add_argument("--limit", type=int, default=20, help="Number of behavior rows to evaluate.")
    parser.add_argument("--history", type=int, default=10, help="Recent clicked history size.")
    parser.add_argument("--llm-model", default="gpt-5-nano", help="OpenAI text model for profile generation.")
    parser.add_argument("--embedding-model", default="text-embedding-3-small", help="OpenAI embedding model.")
    parser.add_argument("--reasoning-effort", default="minimal", help="Responses API reasoning effort.")
    parser.add_argument("--max-output-tokens", type=int, default=1200, help="Max output tokens per profile.")
    parser.add_argument(
        "--item-cache-path",
        type=Path,
        default=PROJECT_ROOT / "cache" / "embeddings" / "mind_embeddings.sqlite",
        help="SQLite cache path for item embeddings.",
    )
    parser.add_argument(
        "--profile-cache-path",
        type=Path,
        default=PROJECT_ROOT / "cache" / "llm_profiles" / "user_profiles_v1.sqlite",
        help="SQLite cache path for generated LLM profiles.",
    )
    parser.add_argument(
        "--profile-embedding-cache-path",
        type=Path,
        default=PROJECT_ROOT / "cache" / "embeddings" / "llm_profile_embeddings.sqlite",
        help="SQLite cache path for LLM profile embeddings.",
    )
    parser.add_argument("--progress-interval", type=int, default=5, help="Print progress every N rows.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_dir = args.data_dir / f"{args.variant}_train"
    split_dir = args.data_dir / f"{args.variant}_{args.split}"

    print(f"Dataset: {args.variant}", flush=True)
    print(f"Split: {args.split}", flush=True)
    print(f"Limit: {args.limit}", flush=True)
    print(f"History items: {args.history}", flush=True)
    print(f"LLM model: {args.llm_model}", flush=True)
    print(f"Embedding model: {args.embedding_model}", flush=True)
    print(flush=True)

    news = read_news(train_dir / "news.tsv") | read_news(split_dir / "news.tsv")
    behaviors = take_behaviors(split_dir / "behaviors.tsv", args.limit)

    item_vectors = load_required_item_vectors(
        item_cache_path=args.item_cache_path,
        embedding_model=args.embedding_model,
        news=news,
        behaviors=behaviors,
        history=args.history,
    )
    item_model = EmbeddingModel(vectors=item_vectors)

    profile_cache = SQLiteProfileCache(args.profile_cache_path)
    profile_embedding_cache = SQLiteEmbeddingCache(args.profile_embedding_cache_path)
    responses_client = OpenAIResponsesClient(model=args.llm_model)
    embedding_client = OpenAIEmbeddingClient(model=args.embedding_model)

    labels_by_impression: list[list[int]] = []
    embedding_mean_scores: list[list[float]] = []
    llm_profile_scores: list[list[float]] = []
    llm_interest_max_scores: list[list[float]] = []
    llm_interest_sum_scores: list[list[float]] = []

    generated_profiles = 0
    profile_cache_hits = 0
    generated_profile_embeddings = 0
    profile_embedding_cache_hits = 0
    total_llm_input_tokens = 0
    total_llm_output_tokens = 0
    total_embedding_tokens = 0

    started = perf_counter()
    try:
        for index, behavior in enumerate(behaviors, start=1):
            profile, profile_was_cached, response_tokens = get_or_create_profile(
                behavior=behavior,
                news=news,
                cache=profile_cache,
                client=responses_client,
                llm_model=args.llm_model,
                history=args.history,
                reasoning_effort=args.reasoning_effort,
                max_output_tokens=args.max_output_tokens,
            )
            profile_cache_hits += int(profile_was_cached)
            generated_profiles += int(not profile_was_cached)
            total_llm_input_tokens += response_tokens[0]
            total_llm_output_tokens += response_tokens[1]

            profile_vector, embedding_was_cached, embedding_tokens = get_or_create_profile_embedding(
                profile=profile,
                profile_cache_key=profile_cache_key_for_behavior(behavior, args.llm_model, args.history),
                cache=profile_embedding_cache,
                client=embedding_client,
                embedding_model=args.embedding_model,
            )
            profile_embedding_cache_hits += int(embedding_was_cached)
            generated_profile_embeddings += int(not embedding_was_cached)
            total_embedding_tokens += embedding_tokens

            interest_vectors, interest_embedding_stats = get_or_create_interest_embeddings(
                profile=profile,
                profile_cache_key=profile_cache_key_for_behavior(behavior, args.llm_model, args.history),
                cache=profile_embedding_cache,
                client=embedding_client,
                embedding_model=args.embedding_model,
            )
            generated_profile_embeddings += interest_embedding_stats["generated"]
            profile_embedding_cache_hits += interest_embedding_stats["cache_hits"]
            total_embedding_tokens += interest_embedding_stats["tokens"]

            labels_by_impression.append([label for _, label in behavior.impressions])
            embedding_mean_scores.append(
                score_behavior_embedding(
                    behavior,
                    item_model,
                    recent_history=args.history,
                    mode=EmbeddingScoringMode.MEAN,
                )
            )
            llm_profile_scores.append(score_behavior_with_profile_vector(behavior, item_model, profile_vector))
            llm_interest_max_scores.append(score_behavior_with_interest_vectors(behavior, item_model, interest_vectors, mode="max"))
            llm_interest_sum_scores.append(score_behavior_with_interest_vectors(behavior, item_model, interest_vectors, mode="sum"))

            if args.progress_interval and index % args.progress_interval == 0:
                elapsed = perf_counter() - started
                print(
                    f"Processed {index:,}/{len(behaviors):,} rows in {elapsed:.2f}s "
                    f"(profiles generated={generated_profiles}, profile cache hits={profile_cache_hits})",
                    flush=True,
                )
    finally:
        profile_cache.close()
        profile_embedding_cache.close()

    embedding_mean_metrics = evaluate_impressions(labels_by_impression, embedding_mean_scores)
    llm_profile_metrics = evaluate_impressions(labels_by_impression, llm_profile_scores)
    llm_interest_max_metrics = evaluate_impressions(labels_by_impression, llm_interest_max_scores)
    llm_interest_sum_metrics = evaluate_impressions(labels_by_impression, llm_interest_sum_scores)
    elapsed = perf_counter() - started

    print(flush=True)
    print("LLM profile baseline metrics", flush=True)
    print("----------------------------", flush=True)
    print(
        f"{'Model':<22} {'Impressions':>12} {'AUC':>8} {'MRR':>8} "
        f"{'nDCG@5':>8} {'nDCG@10':>9}",
        flush=True,
    )
    print_metrics_row("EmbeddingMean", embedding_mean_metrics)
    print_metrics_row("LLMProfileSummary", llm_profile_metrics)
    print_metrics_row("LLMInterestWeightedMax", llm_interest_max_metrics)
    print_metrics_row("LLMInterestWeightedSum", llm_interest_sum_metrics)
    print(flush=True)
    print("Cost / cache summary", flush=True)
    print("--------------------", flush=True)
    print(f"profiles generated: {generated_profiles}", flush=True)
    print(f"profile cache hits: {profile_cache_hits}", flush=True)
    print(f"profile embeddings generated: {generated_profile_embeddings}", flush=True)
    print(f"profile embedding cache hits: {profile_embedding_cache_hits}", flush=True)
    print(f"LLM input tokens: {total_llm_input_tokens}", flush=True)
    print(f"LLM output tokens: {total_llm_output_tokens}", flush=True)
    print(f"profile embedding tokens: {total_embedding_tokens}", flush=True)
    print(f"elapsed seconds: {elapsed:.2f}", flush=True)


def take_behaviors(path: Path, limit: int) -> list[BehaviorRecord]:
    behaviors: list[BehaviorRecord] = []
    for behavior in iter_behaviors(path):
        behaviors.append(behavior)
        if len(behaviors) >= limit:
            break
    return behaviors


def load_required_item_vectors(
    item_cache_path: Path,
    embedding_model: str,
    news: dict,
    behaviors: list[BehaviorRecord],
    history: int,
) -> dict[str, list[float]]:
    required_ids = collect_required_news_ids(behaviors, history)
    required_texts = {news_id: news_text(news[news_id]) for news_id in required_ids if news_id in news}
    cache = SQLiteEmbeddingCache(item_cache_path)
    try:
        missing_ids = cache.missing_ids(embedding_model, required_texts)
        if missing_ids:
            raise RuntimeError(
                "Missing item embeddings in local cache. Run scripts/run_embedding_baseline.py first. "
                f"First missing ids: {', '.join(missing_ids[:5])}"
            )
        vectors = cache.load_vectors(embedding_model, required_texts)
    finally:
        cache.close()

    print(f"Loaded required item vectors: {len(vectors):,}", flush=True)
    return normalize_vectors(vectors)


def collect_required_news_ids(behaviors: list[BehaviorRecord], history: int) -> list[str]:
    ordered_ids: list[str] = []
    seen: set[str] = set()
    for behavior in behaviors:
        history_ids = behavior.history[-history:] if history > 0 else behavior.history
        candidate_ids = [news_id for news_id, _ in behavior.impressions]
        for news_id in [*history_ids, *candidate_ids]:
            if news_id not in seen:
                seen.add(news_id)
                ordered_ids.append(news_id)
    return ordered_ids


def get_or_create_profile(
    behavior: BehaviorRecord,
    news: dict,
    cache: SQLiteProfileCache,
    client: OpenAIResponsesClient,
    llm_model: str,
    history: int,
    reasoning_effort: str,
    max_output_tokens: int,
) -> tuple[ParsedUserProfile, bool, tuple[int, int]]:
    history_key = build_history_key(behavior.history, history)
    cache_key = build_profile_cache_key(PROFILE_PROMPT_VERSION, llm_model, history_key)
    cached = cache.get(cache_key)
    if cached:
        return ParsedUserProfile(data=cached.profile, raw_text=cached.raw_response), True, (0, 0)

    prompt = build_profile_prompt(behavior.history, news, max_history=history)
    response = client.create_text(
        prompt,
        reasoning_effort=reasoning_effort,
        max_output_tokens=max_output_tokens,
    )
    parsed = parse_user_profile(response.text)
    cache.upsert(
        cache_key=cache_key,
        prompt_version=PROFILE_PROMPT_VERSION,
        model=response.model,
        history_key=history_key,
        profile=parsed.data,
        raw_response=response.text,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        total_tokens=response.total_tokens,
    )
    return parsed, False, (response.input_tokens, response.output_tokens)


def profile_cache_key_for_behavior(behavior: BehaviorRecord, llm_model: str, history: int) -> str:
    history_key = build_history_key(behavior.history, history)
    return build_profile_cache_key(PROFILE_PROMPT_VERSION, llm_model, history_key)


def get_or_create_profile_embedding(
    profile: ParsedUserProfile,
    profile_cache_key: str,
    cache: SQLiteEmbeddingCache,
    client: OpenAIEmbeddingClient,
    embedding_model: str,
) -> tuple[list[float], bool, int]:
    profile_text = profile.profile_embedding_text()
    profile_id = f"{PROFILE_EMBEDDING_PREFIX}{profile_cache_key}"
    cached_vectors = cache.load_vectors(embedding_model, {profile_id: profile_text})
    if profile_id in cached_vectors:
        return normalize_vector(cached_vectors[profile_id]), True, 0

    response = client.embed_texts([profile_text])
    vector = response.vectors[0]
    cache.upsert_many(embedding_model, [(profile_id, profile_text, vector, response.prompt_tokens)])
    return normalize_vector(vector), False, response.prompt_tokens


def get_or_create_interest_embeddings(
    profile: ParsedUserProfile,
    profile_cache_key: str,
    cache: SQLiteEmbeddingCache,
    client: OpenAIEmbeddingClient,
    embedding_model: str,
) -> tuple[list[tuple[list[float], float]], dict[str, int]]:
    interests = profile_interest_texts(profile)
    if not interests:
        return [], {"generated": 0, "cache_hits": 0, "tokens": 0}

    vectors_with_weights: list[tuple[list[float], float]] = []
    missing: list[tuple[str, str, float]] = []
    cache_hits = 0

    for index, (interest_text, weight) in enumerate(interests):
        interest_id = f"{PROFILE_EMBEDDING_PREFIX}{profile_cache_key}:interest:{index}"
        cached_vectors = cache.load_vectors(embedding_model, {interest_id: interest_text})
        if interest_id in cached_vectors:
            vectors_with_weights.append((normalize_vector(cached_vectors[interest_id]), weight))
            cache_hits += 1
        else:
            missing.append((interest_id, interest_text, weight))

    generated = 0
    tokens = 0
    if missing:
        texts = [text for _, text, _ in missing]
        response = client.embed_texts(texts)
        rows = []
        for (interest_id, interest_text, weight), vector in zip(missing, response.vectors):
            rows.append((interest_id, interest_text, vector, response.prompt_tokens // len(missing)))
            vectors_with_weights.append((normalize_vector(vector), weight))
        cache.upsert_many(embedding_model, rows)
        generated = len(missing)
        tokens = response.prompt_tokens

    return vectors_with_weights, {"generated": generated, "cache_hits": cache_hits, "tokens": tokens}


def profile_interest_texts(profile: ParsedUserProfile) -> list[tuple[str, float]]:
    interests: list[tuple[str, float]] = []
    for field in ("stable_interests", "short_term_interests"):
        for interest in profile.data.get(field, []) or []:
            topic = str(interest.get("topic", "")).strip()
            if not topic:
                continue
            keywords = ", ".join(str(keyword) for keyword in interest.get("keywords", []) or [])
            freshness = str(interest.get("freshness_sensitivity", "")).strip()
            weight = parse_interest_weight(interest.get("weight", 0.0))
            text = f"{field}: {topic}; keywords: {keywords}"
            if freshness:
                text += f"; freshness_sensitivity: {freshness}"
            interests.append((text, weight))

    weight_sum = sum(weight for _, weight in interests)
    if weight_sum <= 0.0 and interests:
        uniform_weight = 1.0 / len(interests)
        return [(text, uniform_weight) for text, _ in interests]
    if weight_sum > 0.0:
        return [(text, weight / weight_sum) for text, weight in interests]
    return interests


def parse_interest_weight(value) -> float:
    try:
        weight = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, weight))


def score_behavior_with_profile_vector(
    behavior: BehaviorRecord,
    model: EmbeddingModel,
    profile_vector: list[float],
) -> list[float]:
    return [model.score(profile_vector, news_id) for news_id, _ in behavior.impressions]


def score_behavior_with_interest_vectors(
    behavior: BehaviorRecord,
    model: EmbeddingModel,
    interest_vectors: list[tuple[list[float], float]],
    mode: str,
) -> list[float]:
    if not interest_vectors:
        return [0.0 for _ in behavior.impressions]

    scores: list[float] = []
    for news_id, _ in behavior.impressions:
        candidate_vector = model.vectors.get(news_id)
        if not candidate_vector:
            scores.append(0.0)
            continue

        weighted_scores = [
            weight * dot_product(interest_vector, candidate_vector)
            for interest_vector, weight in interest_vectors
        ]
        if mode == "max":
            scores.append(max(weighted_scores))
        elif mode == "sum":
            scores.append(sum(weighted_scores))
        else:
            raise ValueError(f"Unsupported interest scoring mode: {mode}")

    return scores


def dot_product(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return 0.0
    return sum(left_value * right_value for left_value, right_value in zip(left, right))


def print_metrics_row(name: str, metrics) -> None:
    print(
        f"{name:<22} {metrics.impressions:>12,} {metrics.auc:>8.4f} "
        f"{metrics.mrr:>8.4f} {metrics.ndcg_at_5:>8.4f} {metrics.ndcg_at_10:>9.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
