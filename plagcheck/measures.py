"""Similarity measures, written from scratch with the standard library only."""

from __future__ import annotations

import math
from collections import Counter
from difflib import SequenceMatcher


def shingles(tokens: list[str], n: int) -> set[str]:
    """Word n-grams as a set. A text shorter than n words becomes one shingle."""
    if not tokens:
        return set()
    if len(tokens) < n:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def containment(part: set[str], whole: set[str]) -> float:
    """Share of `part` that also appears in `whole`."""
    return len(part & whole) / len(part) if part else 0.0


def tfidf_vectors(token_lists: list[list[str]]) -> list[dict[str, float]]:
    """Unit-length TF-IDF vector (as a dict) for each document, unigrams only."""
    doc_count = len(token_lists)
    doc_freq: Counter[str] = Counter()
    for toks in token_lists:
        doc_freq.update(set(toks))
    idf = {term: math.log((1 + doc_count) / (1 + df)) + 1 for term, df in doc_freq.items()}

    vectors = []
    for toks in token_lists:
        weights = {t: (1 + math.log(c)) * idf[t] for t, c in Counter(toks).items()}
        length = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        vectors.append({t: w / length for t, w in weights.items()})
    return vectors


def cosine(u: dict[str, float], v: dict[str, float]) -> float:
    if len(u) > len(v):
        u, v = v, u
    return sum(weight * v.get(term, 0.0) for term, weight in u.items())


def edit_ratio(a: list[str], b: list[str]) -> float:
    """Order-aware similarity of two token sequences, in [0, 1]."""
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()
