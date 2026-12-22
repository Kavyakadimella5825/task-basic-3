"""Compare documents, score each pair, assign a verdict and collect evidence.

Scoring rule (own design):
    score = 0.5 * cosine + 0.3 * containment + 0.2 * edit_ratio
If containment is 90% or more, the score is at least the containment value, so a
copied passage hidden inside a long essay is not diluted away.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field
from typing import Mapping

from .measures import containment, cosine, edit_ratio, shingles, tfidf_vectors
from .text import sentences, tokens

VERDICTS = ("NONE", "LOW", "MEDIUM", "HIGH")
CONTAINMENT_OVERRIDE = 0.90


@dataclass(frozen=True)
class Cutoffs:
    low: float = 0.20
    medium: float = 0.45
    high: float = 0.70

    def __post_init__(self) -> None:
        if not 0.0 <= self.low <= self.medium <= self.high <= 1.0:
            raise ValueError("cutoffs must satisfy 0 <= low <= medium <= high <= 1")

    def verdict(self, score: float) -> str:
        if score >= self.high:
            return "HIGH"
        if score >= self.medium:
            return "MEDIUM"
        if score >= self.low:
            return "LOW"
        return "NONE"


@dataclass
class SentenceMatch:
    sentence: str        # from the first document
    counterpart: str     # closest sentence in the second document
    similarity: float    # 0-1


@dataclass
class PairResult:
    first: str
    second: str
    score: float
    verdict: str
    cosine: float
    containment: float
    edit: float
    matches: list[SentenceMatch] = field(default_factory=list)
    coverage: float = 0.0   # share of the first document's sentences that have a match

    def as_dict(self) -> dict:
        data = asdict(self)
        data["matches"] = [asdict(m) for m in self.matches]
        return data


@dataclass
class Report:
    results: list[PairResult]
    skipped: dict[str, str]
    documents: list[str]
    settings: dict

    def at_least(self, verdict: str) -> list[PairResult]:
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}")
        floor = VERDICTS.index(verdict)
        return [r for r in self.results if VERDICTS.index(r.verdict) >= floor]


class Checker:
    """Run the comparison.

    n: word n-gram size used for containment (3 means word trigrams).
    cutoffs: score thresholds for LOW / MEDIUM / HIGH.
    drop_stopwords: ignore common words such as "the" and "of".
    sentence_cutoff: 0-1 similarity needed for two sentences to count as a match.
    """

    def __init__(
        self,
        n: int = 3,
        cutoffs: Cutoffs | None = None,
        drop_stopwords: bool = False,
        sentence_cutoff: float = 0.80,
        min_sentence_words: int = 5,
    ) -> None:
        if n < 1:
            raise ValueError("n must be at least 1")
        if not 0.0 <= sentence_cutoff <= 1.0:
            raise ValueError("sentence_cutoff must be between 0 and 1")
        self.n = n
        self.cutoffs = cutoffs or Cutoffs()
        self.drop_stopwords = drop_stopwords
        self.sentence_cutoff = sentence_cutoff
        self.min_sentence_words = min_sentence_words

    def compare(self, documents: Mapping[str, str], target: str | None = None) -> Report:
        """Compare every pair in ``documents``, or only pairs that include ``target``."""
        if target is not None and target not in documents:
            raise ValueError(f"target {target!r} is not one of the documents")
        keep = None if target is None else (lambda a, b: target in (a, b))
        return self._run(documents, keep)

    def compare_across(self, submissions: Mapping[str, str], sources: Mapping[str, str]) -> Report:
        """Compare each submitted document with each source document, never within a group.

        Use this to check submissions against a library of reference texts.
        """
        if not submissions or not sources:
            raise ValueError("both submissions and sources must contain at least one document")
        overlap = set(submissions) & set(sources)
        if overlap:
            raise ValueError(f"names appear in both groups: {sorted(overlap)}")
        group_of = {name: "submission" for name in submissions}
        group_of.update({name: "source" for name in sources})
        keep = lambda a, b: group_of[a] != group_of[b]  # noqa: E731 - one side each
        return self._run({**submissions, **sources}, keep)

    def _run(self, documents: Mapping[str, str], keep) -> Report:
        if not isinstance(documents, Mapping):
            raise TypeError("documents must be a mapping of name -> text")

        names, token_lists, skipped = [], [], {}
        for name, text in documents.items():
            toks = tokens(text, self.drop_stopwords)
            if toks:
                names.append(name)
                token_lists.append(toks)
            else:
                skipped[name] = "no words left after cleaning"
        if len(names) < 2:
            raise ValueError("at least two documents with text are needed")

        vectors = tfidf_vectors(token_lists)
        grams = {name: shingles(toks, self.n) for name, toks in zip(names, token_lists)}
        tokens_by_name = dict(zip(names, token_lists))

        results = []
        for a, b in itertools.combinations(names, 2):
            if keep is not None and not keep(a, b):
                continue
            i, j = names.index(a), names.index(b)
            cos = cosine(vectors[i], vectors[j])
            cont = max(containment(grams[a], grams[b]), containment(grams[b], grams[a]))
            edit = edit_ratio(tokens_by_name[a], tokens_by_name[b])
            score = 0.5 * cos + 0.3 * cont + 0.2 * edit
            if cont >= CONTAINMENT_OVERRIDE:
                score = max(score, cont)
            score = round(min(max(score, 0.0), 1.0), 4)
            verdict = self.cutoffs.verdict(score)

            result = PairResult(a, b, score, verdict, round(cos, 4), round(cont, 4), round(edit, 4))
            if verdict != "NONE":
                result.matches, result.coverage = self._sentence_evidence(documents[a], documents[b])
            results.append(result)

        results.sort(key=lambda r: r.score, reverse=True)
        return Report(
            results=results,
            skipped=skipped,
            documents=list(documents),
            settings={
                "n": self.n,
                "cutoffs": asdict(self.cutoffs),
                "drop_stopwords": self.drop_stopwords,
                "sentence_cutoff": self.sentence_cutoff,
            },
        )

    def _sentence_evidence(self, text_a: str, text_b: str) -> tuple[list[SentenceMatch], float]:
        """For each long-enough sentence in A, find its closest sentence in B."""
        candidates_b = [(s, tokens(s, self.drop_stopwords)) for s in sentences(text_b)]
        candidates_b = [(s, t) for s, t in candidates_b if len(t) >= self.min_sentence_words]
        sentences_a = [s for s in sentences(text_a) if len(tokens(s, self.drop_stopwords)) >= self.min_sentence_words]
        if not sentences_a or not candidates_b:
            return [], 0.0

        matches = []
        for sentence in sentences_a:
            words_a = tokens(sentence, self.drop_stopwords)
            best_sentence, best_score = None, 0.0
            for other, words_b in candidates_b:
                score = edit_ratio(words_a, words_b)
                if score > best_score:
                    best_sentence, best_score = other, score
            if best_sentence is not None and best_score >= self.sentence_cutoff:
                matches.append(SentenceMatch(sentence, best_sentence, round(best_score, 3)))
        return matches, len(matches) / len(sentences_a)
