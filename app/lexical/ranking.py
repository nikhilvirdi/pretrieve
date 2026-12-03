from collections import Counter
from collections.abc import Mapping
from math import log
from types import MappingProxyType

from app.lexical.models import Child, RetrievalConfig
from app.lexical.tokenization import words

type Ranking = list[tuple[str, float]]


def term_statistics(children: tuple[Child, ...]) -> tuple[Counter[str], int]:
    frequencies: Counter[str] = Counter()
    total = 0
    for child in children:
        frequencies.update(term for term, _ in child.terms)
        total += sum(count for _, count in child.terms)
    return frequencies, total


class BM25:
    def __init__(self, children: tuple[Child, ...], config: RetrievalConfig):
        doc_count = len(children)
        frequencies, total = term_statistics(children)
        if not frequencies:
            raise ValueError("BM25 requires at least one indexed word.")
        self.counts: Mapping[str, Mapping[str, int]] = MappingProxyType(
            {child.id: MappingProxyType(dict(child.terms)) for child in children}
        )
        raw = {
            word: log((doc_count - count + 0.5) / (count + 0.5))
            for word, count in frequencies.items()
        }
        floor = config.bm25_negative_idf_fraction * sum(raw.values()) / len(raw)
        self.idf = MappingProxyType(
            {word: score if score >= 0 else floor for word, score in raw.items()}
        )
        average = total / doc_count
        self.k1 = config.bm25_k1
        b = config.bm25_b
        self.norm = MappingProxyType(
            {
                child.id: self.k1
                * (1 - b + b * sum(count for _, count in child.terms) / average)
                for child in children
            }
        )

    def search(self, query: str, depth: int) -> Ranking:
        terms = Counter(word for word in words(query) if word in self.idf)
        if not terms:
            return []
        scores = {
            key: sum(
                count
                * self.idf[word]
                * frequency
                * (self.k1 + 1)
                / (frequency + self.norm[key])
                for word, count in terms.items()
                if (frequency := counts.get(word, 0))
            )
            for key, counts in self.counts.items()
        }
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:depth]
