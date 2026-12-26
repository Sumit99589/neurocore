"""Common byte-preserving tokenizer operations and the versioned on-disk format."""

import json
import operator
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

SPECIALS = ("<pad>", "<bos>", "<eos>")
OFFSET = len(SPECIALS)
MIN_VOCAB = OFFSET + 256
FORMAT = "neurocore-byte-bpe-v1"


def validate_size(size: int) -> None:
    if not isinstance(size, int) or not MIN_VOCAB <= size <= 65536:
        raise ValueError(f"vocab_size must be an integer in [{MIN_VOCAB}, 65536]")


def read_artifact(path: str | Path) -> dict:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("format") != FORMAT:
        raise ValueError("Unsupported tokenizer format")
    return record


class Tokenizer(ABC):
    pad_id, bos_id, eos_id = range(OFFSET)
    backend: str
    _vocab: tuple[bytes, ...]

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def token_bytes(self, token_id: int) -> bytes:
        idx = operator.index(token_id)
        if idx < 0 or idx >= self.vocab_size:
            raise ValueError(f"Token id {idx} outside vocabulary")
        return self._vocab[idx]

    def display(self, token_id: int) -> str:
        """Show a piece in isolation, escaping incomplete UTF-8 byte sequences."""
        raw = self.token_bytes(token_id)
        return SPECIALS[token_id] if token_id < OFFSET else raw.decode("utf-8", "backslashreplace")

    def vocabulary(self) -> dict[int, str]:
        return {i: self.display(i) for i in range(self.vocab_size)}

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Encode literal text without inserting or interpreting any specials."""

    def encode_batch(self, texts: Iterable[str]) -> list[list[int]]:
        return [self.encode(text) for text in texts]

    def decode(self, ids: Iterable[int], *, errors: str = "replace") -> str:
        # Partial Unicode sequences can cross token boundaries. Decode after joining.
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors)

    def frequencies(self, texts: Iterable[str]) -> Counter[int]:
        return Counter(token for text in texts for token in self.encode(text))

    def _trace(self, text: str) -> list[dict[str, int]]:
        return []

    def inspect(self, text: str) -> dict:
        ids = self.encode(text)
        raw = text.encode("utf-8")
        return {
            "text": text,
            "backend": self.backend,
            "bytes": list(raw),
            "ids": ids,
            "pieces": [self.display(i) for i in ids],
            "piece_bytes": [list(self.token_bytes(i)) for i in ids],
            "decoded": self.decode(ids),
            "steps": self._trace(text),
            "frequencies": dict(Counter(ids)),
            "vocab_size": self.vocab_size,
            "compression": len(raw) / len(ids) if ids else 0.0,
        }

    @abstractmethod
    def _state(self) -> dict:
        """JSON payload identifying the exact vocabulary and merge order."""

    def save(self, path: str | Path) -> None:
        record = {"format": FORMAT, "backend": self.backend, **self._state()}
        Path(path).write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
