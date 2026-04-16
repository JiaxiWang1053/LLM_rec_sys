from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mind_loader import iter_behaviors, read_news  # noqa: E402
from src.llm.openai_responses import OpenAIResponsesClient  # noqa: E402
from src.llm.profile_cache import (  # noqa: E402
    SQLiteProfileCache,
    build_history_key,
    build_profile_cache_key,
)
from src.llm.profile_prompt import PROFILE_PROMPT_VERSION, build_profile_prompt  # noqa: E402
from src.llm.user_profile import parse_user_profile  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate and cache LLM user profiles for MIND histories.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing MINDsmall_train and MINDsmall_dev.",
    )
    parser.add_argument("--variant", default="MINDsmall", help="Dataset variant prefix.")
    parser.add_argument("--split", choices=["train", "dev"], default="dev", help="Behavior split to sample.")
    parser.add_argument("--limit", type=int, default=5, help="Number of behavior rows to process.")
    parser.add_argument("--history", type=int, default=10, help="Recent clicked history size.")
    parser.add_argument("--model", default="gpt-5-nano", help="OpenAI text model for profile generation.")
    parser.add_argument("--reasoning-effort", default="minimal", help="Responses API reasoning effort.")
    parser.add_argument("--max-output-tokens", type=int, default=1200, help="Max output tokens per profile.")
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=PROJECT_ROOT / "cache" / "llm_profiles" / "user_profiles_v1.sqlite",
        help="SQLite profile cache path.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the first prompt without calling the API.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_dir = args.data_dir / f"{args.variant}_train"
    split_dir = args.data_dir / f"{args.variant}_{args.split}"
    news = read_news(train_dir / "news.tsv") | read_news(split_dir / "news.tsv")
    behavior_path = split_dir / "behaviors.tsv"

    print(f"Dataset: {args.variant}", flush=True)
    print(f"Split: {args.split}", flush=True)
    print(f"Model: {args.model}", flush=True)
    print(f"History items: {args.history}", flush=True)
    print(f"Limit: {args.limit}", flush=True)
    print(f"Cache path: {args.cache_path}", flush=True)
    print(flush=True)

    cache = None if args.dry_run else SQLiteProfileCache(args.cache_path)
    client = None if args.dry_run else OpenAIResponsesClient(model=args.model)
    started = perf_counter()
    generated = 0
    cache_hits = 0
    total_input_tokens = 0
    total_output_tokens = 0

    try:
        for row_index, behavior in enumerate(iter_behaviors(behavior_path), start=1):
            if row_index > args.limit:
                break

            history_key = build_history_key(behavior.history, args.history)
            cache_key = build_profile_cache_key(PROFILE_PROMPT_VERSION, args.model, history_key)
            cached = cache.get(cache_key) if cache else None
            if cached:
                cache_hits += 1
                print(
                    f"[{row_index}/{args.limit}] cache hit user={behavior.user_id} "
                    f"summary={str(cached.profile.get('profile_summary', ''))[:120]}",
                    flush=True,
                )
                continue

            prompt = build_profile_prompt(behavior.history, news, max_history=args.history)
            if args.dry_run:
                print(prompt)
                break

            response = client.create_text(
                prompt,
                reasoning_effort=args.reasoning_effort,
                max_output_tokens=args.max_output_tokens,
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

            generated += 1
            total_input_tokens += response.input_tokens
            total_output_tokens += response.output_tokens
            print(
                f"[{row_index}/{args.limit}] generated user={behavior.user_id} "
                f"status={response.status} input_tokens={response.input_tokens} "
                f"output_tokens={response.output_tokens} summary={parsed.profile_summary[:120]}",
                flush=True,
            )

    finally:
        if cache:
            cache.close()

    elapsed = perf_counter() - started
    print(flush=True)
    print("LLM profile generation summary", flush=True)
    print("------------------------------", flush=True)
    print(f"processed rows: {min(args.limit, row_index if 'row_index' in locals() else 0)}", flush=True)
    print(f"generated: {generated}", flush=True)
    print(f"cache hits: {cache_hits}", flush=True)
    print(f"input tokens: {total_input_tokens}", flush=True)
    print(f"output tokens: {total_output_tokens}", flush=True)
    print(f"elapsed seconds: {elapsed:.2f}", flush=True)


if __name__ == "__main__":
    main()
