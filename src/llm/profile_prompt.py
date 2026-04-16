from __future__ import annotations

from src.data.mind_loader import NewsRecord


PROFILE_PROMPT_VERSION = "llm_profile_v1"


def build_profile_prompt(
    history_ids: tuple[str, ...],
    news: dict[str, NewsRecord],
    max_history: int = 10,
) -> str:
    selected_ids = history_ids[-max_history:] if max_history > 0 else history_ids
    history_blocks = []
    for index, news_id in enumerate(selected_ids, start=1):
        record = news.get(news_id)
        if not record:
            continue
        history_blocks.append(format_history_item(index, record))

    history_text = "\n\n".join(history_blocks) if history_blocks else "No readable clicked news history."

    return f"""You are building a structured user profile for a news recommendation system.

The user's clicked news are listed from oldest to newest. Newer clicks may matter more, but do not blindly over-weight noisy one-off clicks.

Your task:
1. Identify stable recurring interests.
2. Identify short-term emerging interests.
3. Identify one-off or noisy clicks that should not dominate recommendations.
4. Assign weights between 0 and 1. The sum of weights across stable_interests and short_term_interests should be close to 1.
5. Prefer specific topics, entities, and intents over broad categories.
6. Keep the output compact: at most 3 stable interests, at most 3 short-term interests, at most 4 keywords per interest, and profile_summary under 40 words.

Return valid JSON only. Do not include markdown fences or explanatory text.

JSON schema:
{{
  "stable_interests": [
    {{
      "topic": "specific recurring user interest",
      "weight": 0.0,
      "keywords": ["keyword or entity"],
      "evidence_news_ids": ["news id"]
    }}
  ],
  "short_term_interests": [
    {{
      "topic": "specific recent or emerging user interest",
      "weight": 0.0,
      "keywords": ["keyword or entity"],
      "evidence_news_ids": ["news id"],
      "freshness_sensitivity": "low|medium|high"
    }}
  ],
  "one_off_clicks": [
    {{
      "news_id": "news id",
      "reason": "why this appears noisy or weak"
    }}
  ],
  "profile_summary": "one concise paragraph describing the user's current news interests"
}}

User clicked news:
{history_text}
"""


def format_history_item(index: int, record: NewsRecord) -> str:
    return "\n".join(
        [
            f"[{index}]",
            f"News ID: {record.news_id}",
            f"Category: {record.category} / {record.subcategory}",
            f"Title: {record.title}",
            f"Abstract: {record.abstract}",
        ]
    )
