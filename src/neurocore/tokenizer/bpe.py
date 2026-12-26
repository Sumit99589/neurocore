"""Reference byte pair encoding with explicit adjacent-pair statistics."""

import heapq
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from .base import MIN_VOCAB, OFFSET, Tokenizer, read_artifact, validate_size

MAX_TRAIN_BYTES = 4 * 1024**2
# Every character belongs to exactly one span, including leading/trailing whitespace.
# Bound long runs so the iterative reference encoder handles unbroken strings too.
SPANS = re.compile(r" ?\w+| ?[^\w\s]+|\s")
SPAN_LENGTH = 64
Pair = tuple[int, int]
Word = tuple[int, ...]


def _spans(text: str) -> Iterator[bytes]:
    for match in SPANS.finditer(text):
        part = match.group()
        for start in range(0, len(part), SPAN_LENGTH):
            yield part[start : start + SPAN_LENGTH].encode("utf-8")


def _byte_ids(span: bytes) -> Word:
    return tuple(b + OFFSET for b in span)


def _merge(word: Word, pair: Pair, new_id: int) -> Word:
    """Replace non-overlapping occurrences left to right, even for (a, a)."""
    merged = []
    i = 0
    while i < len(word):
        if i + 1 < len(word) and word[i] == pair[0] and word[i + 1] == pair[1]:
            merged.append(new_id)
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return tuple(merged)


def _learn(spans: Counter[bytes], limit: int) -> list[Pair]:
    # Keep unique spans and their multiplicity separate. Updating the inverted
    # index only for changed spans avoids rescanning the corpus after each merge.
    words = [_byte_ids(span) for span in spans]
    weights = list(spans.values())
    counts: Counter[Pair] = Counter()
    occurrences: dict[Pair, set[int]] = defaultdict(set)
    for i, word in enumerate(words):
        for pair in pairwise(word):
            counts[pair] += weights[i]
            occurrences[pair].add(i)
    # Stale heap entries are discarded on pop. Ties resolve to the smallest pair.
    heap = [(-count, pair) for pair, count in counts.items()]
    heapq.heapify(heap)
    merges = []
    while heap and len(merges) < limit:
        negative, winner = heapq.heappop(heap)
        if counts[winner] != -negative:
            continue
        token = MIN_VOCAB + len(merges)
        merges.append(winner)
        changed = set()
        for i in tuple(occurrences[winner]):
            old = words[i]
            words[i] = new = _merge(old, winner, token)
            before, after = Counter(pairwise(old)), Counter(pairwise(new))
            for pair in before.keys() | after.keys():
                delta = after[pair] - before[pair]
                if not delta:
                    continue
                changed.add(pair)
                counts[pair] += weights[i] * delta
                if after[pair]:
                    occurrences[pair].add(i)
                else:
                    occurrences[pair].remove(i)
        for pair in changed:
            if counts[pair] > 0:
                heapq.heappush(heap, (-counts[pair], pair))
    return merges


class ByteBPE(Tokenizer):
    backend = "reference"

    def __init__(self, merges: Iterable[Pair] = ()):
        table = [b""] * OFFSET + [bytes([i]) for i in range(256)]
        self._ranks: dict[Pair, int] = {}
        for left, right in merges:
            pair = left, right
            if (
                any(type(i) is not int or not OFFSET <= i < len(table) for i in pair)
                or pair in self._ranks
                or len(table[left]) + len(table[right]) > 4 * SPAN_LENGTH
            ):
                raise ValueError("Invalid reference BPE merge")
            self._ranks[pair] = len(table)
            table.append(table[left] + table[right])
        validate_size(len(table))
        self._vocab = tuple(table)
        self._cached_span = lru_cache(maxsize=8192)(self._encode_span)

    @property
    def merges(self) -> tuple[Pair, ...]:
        return tuple(self._ranks)

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int) -> "ByteBPE":
        validate_size(vocab_size)
        spans: Counter[bytes] = Counter()
        size = 0
        for text in texts:
            size += len(text.encode("utf-8"))
            if size > MAX_TRAIN_BYTES:
                raise ValueError("Reference BPE exceeds 4 MiB. Bound training texts or use hf.")
            spans.update(_spans(text))
        if not spans:
            raise ValueError("Tokenizer training requires nonempty text")
        return cls(_learn(spans, vocab_size - MIN_VOCAB))

    def _encode_span(self, span: bytes) -> tuple[Word, tuple[tuple[int, int], ...]]:
        ids = _byte_ids(span)
        steps = []
        while len(ids) > 1:
            winner = min(
                ((self._ranks[p], p) for p in pairwise(ids) if p in self._ranks),
                default=None,
            )
            if winner is None:
                break
            token, pair = winner
            merged = _merge(ids, pair, token)
            steps.append((token, len(ids) - len(merged)))
            ids = merged
        return ids, tuple(steps)

    def encode(self, text: str) -> list[int]:
        return [i for span in _spans(text) for i in self._cached_span(span)[0]]

    def _trace(self, text: str) -> list[dict[str, int]]:
        counts: Counter[int] = Counter()
        for span in _spans(text):
            counts.update(dict(self._cached_span(span)[1]))
        return [
            {"left": left, "right": right, "id": token, "count": counts[token]}
            for (left, right), token in self._ranks.items()
            if counts[token]
        ]

    def _state(self) -> dict:
        return {"merges": self.merges}

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPE":
        record = read_artifact(path)
        if record["backend"] != cls.backend:
            raise ValueError("Expected a reference tokenizer")
        return cls(record["merges"])
