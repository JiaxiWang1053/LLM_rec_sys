from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from src.llm.openai_embeddings import read_openai_api_key


OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"


@dataclass(frozen=True)
class ResponseText:
    model: str
    text: str
    status: str
    input_tokens: int
    output_tokens: int
    total_tokens: int


class OpenAIResponsesClient:
    def __init__(self, model: str = "gpt-5-nano", api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key or read_openai_api_key()

    def create_text(
        self,
        prompt: str,
        reasoning_effort: str = "minimal",
        max_output_tokens: int = 1200,
    ) -> ResponseText:
        payload = {
            "model": self.model,
            "input": prompt,
            "reasoning": {"effort": reasoning_effort},
            "max_output_tokens": max_output_tokens,
        }
        request = urllib.request.Request(
            OPENAI_RESPONSES_URL,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI responses request failed: HTTP {exc.code}: {error_body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenAI responses request failed: {exc}") from exc

        parsed = json.loads(body)
        usage = parsed.get("usage", {})
        return ResponseText(
            model=parsed.get("model", self.model),
            text=extract_output_text(parsed),
            status=parsed.get("status", ""),
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            total_tokens=int(usage.get("total_tokens", 0)),
        )


def extract_output_text(response: dict) -> str:
    texts: list[str] = []
    for item in response.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") == "output_text" and content.get("text"):
                texts.append(content["text"])
    return "\n".join(texts).strip()
