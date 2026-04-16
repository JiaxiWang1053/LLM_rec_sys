from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParsedUserProfile:
    data: dict[str, Any]
    raw_text: str

    @property
    def profile_summary(self) -> str:
        return str(self.data.get("profile_summary", "")).strip()

    def profile_embedding_text(self) -> str:
        parts: list[str] = []
        for field in ("stable_interests", "short_term_interests"):
            for interest in self.data.get(field, []) or []:
                topic = interest.get("topic", "")
                weight = interest.get("weight", "")
                keywords = ", ".join(str(keyword) for keyword in interest.get("keywords", []) or [])
                parts.append(f"{field}: {topic}; weight={weight}; keywords={keywords}")

        summary = self.profile_summary
        if summary:
            parts.append(f"profile_summary: {summary}")

        return "\n".join(parts).strip()


def parse_user_profile(text: str) -> ParsedUserProfile:
    cleaned = strip_markdown_fence(text.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        data = json.loads(extract_json_object(cleaned))
    validate_profile_shape(data)
    return ParsedUserProfile(data=data, raw_text=text)


def strip_markdown_fence(text: str) -> str:
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_json_object(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Could not extract JSON object from LLM response.")
    return text[start : end + 1]


def validate_profile_shape(data: Any) -> None:
    if not isinstance(data, dict):
        raise ValueError("LLM profile must be a JSON object.")
    for field in ("stable_interests", "short_term_interests", "one_off_clicks"):
        if field not in data:
            data[field] = []
        if not isinstance(data[field], list):
            raise ValueError(f"LLM profile field must be a list: {field}")
    if "profile_summary" not in data:
        data["profile_summary"] = ""
