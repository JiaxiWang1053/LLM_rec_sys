from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from src.data.mind_loader import BehaviorRecord, NewsRecord


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Bm25Document:
    tokens: tuple[str, ...]
    term_counts: Counter[str]
    length: int


@dataclass(frozen=True)
class Bm25Model:
    documents: dict[str, Bm25Document]
    idf: dict[str, float]
    avg_doc_length: float
    k1: float = 1.5
    b: float = 0.75

    def score_tokens(self, query_tokens: list[str], news_id: str) -> float:
        document = self.documents.get(news_id)
        if not document or not query_tokens:
            return 0.0

        score = 0.0
        query_terms = set(query_tokens)
        length_norm = self.k1 * (1.0 - self.b + self.b * document.length / self.avg_doc_length)

        for term in query_terms:
            term_frequency = document.term_counts.get(term, 0)
            if term_frequency == 0:
                continue
            numerator = term_frequency * (self.k1 + 1.0)
            denominator = term_frequency + length_norm
            score += self.idf.get(term, 0.0) * numerator / denominator

        return score


def fit_bm25(news: dict[str, NewsRecord]) -> Bm25Model:
    documents: dict[str, Bm25Document] = {}
    document_frequency: Counter[str] = Counter()

    for news_id, record in news.items():
        tokens = tuple(tokenize(news_text(record)))
        term_counts = Counter(tokens)
        documents[news_id] = Bm25Document(tokens=tokens, term_counts=term_counts, length=len(tokens))
        document_frequency.update(term_counts.keys())

    document_count = len(documents)
    avg_doc_length = sum(document.length for document in documents.values()) / document_count if document_count else 0.0
    idf = {
        term: math.log(1.0 + (document_count - frequency + 0.5) / (frequency + 0.5))
        for term, frequency in document_frequency.items()
    }

    return Bm25Model(documents=documents, idf=idf, avg_doc_length=avg_doc_length or 1.0)


def score_behavior_bm25(
    behavior: BehaviorRecord,
    model: Bm25Model,
    news: dict[str, NewsRecord],
    recent_history: int = 10,
) -> list[float]:
    query_tokens = user_history_tokens(behavior, model, news, recent_history)
    return [model.score_tokens(query_tokens, news_id) for news_id, _ in behavior.impressions]


def user_history_tokens(
    behavior: BehaviorRecord,
    model: Bm25Model,
    news: dict[str, NewsRecord],
    recent_history: int,
) -> list[str]:
    history_ids = behavior.history[-recent_history:] if recent_history > 0 else behavior.history
    tokens: list[str] = []

    for news_id in history_ids:
        document = model.documents.get(news_id)
        if document:
            tokens.extend(document.tokens)
            continue

        record = news.get(news_id)
        if record:
            tokens.extend(tokenize(news_text(record)))

    return tokens


def news_text(record: NewsRecord) -> str:
    return f"{record.title} {record.abstract}"


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())
