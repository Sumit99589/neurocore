"""Optional Rust ByteLevel BPE via Hugging Face Tokenizers."""

from collections.abc import Iterable

from .base import OFFSET, Tokenizer, validate_size


def _byte_decoder() -> dict[str, int]:
    """Invert the GPT-2 ByteLevel visible-Unicode encoding of the 256 bytes."""
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    hidden = sorted(set(range(256)) - set(visible))
    return {chr(i): i for i in visible} | {chr(256 + j): i for j, i in enumerate(hidden)}


class FastBPE(Tokenizer):
    backend = "hf"

    def __init__(self, tokenizer):
        self.native = tokenizer
        decode = _byte_decoder()
        table = [b""] * OFFSET
        for i in range(tokenizer.get_vocab_size()):
            table.append(bytes(decode[c] for c in tokenizer.id_to_token(i)))
        validate_size(len(table))
        self._vocab = tuple(table)

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int) -> "FastBPE":
        from tokenizers import Tokenizer as Native
        from tokenizers import decoders, models, pre_tokenizers, trainers

        validate_size(vocab_size)
        tok = Native(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size - OFFSET,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
            min_frequency=1,
        )

        def nonempty():
            seen = False
            for text in texts:
                if text:
                    seen = True
                    yield text
            if not seen:
                raise ValueError("Tokenizer training requires nonempty text")

        tok.train_from_iterator(nonempty(), trainer)
        return cls(tok)

    def encode(self, text: str) -> list[int]:
        return [i + OFFSET for i in self.native.encode(text).ids]

    def encode_batch(self, texts: Iterable[str]) -> list[list[int]]:
        return [[i + OFFSET for i in seq.ids] for seq in self.native.encode_batch(list(texts))]

    def _state(self) -> dict:
        return {"native": self.native.to_str()}

    @classmethod
    def from_json(cls, native: str) -> "FastBPE":
        from tokenizers import Tokenizer as Native

        return cls(Native.from_str(native))
