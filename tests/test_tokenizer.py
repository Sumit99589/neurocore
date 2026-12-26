import random
from collections import Counter
from itertools import pairwise

import pytest

from neurocore.tokenizer import ByteBPE, load_tokenizer, train_tokenizer

CORPUS = ["Once upon a time 👋", "Once upon a hill.", "AΔ 水 moon", "👩🏿‍💻"]
SAMPLES = [
    "",
    "       ",
    "e\u0301 ≠ é",
    "z\0 oo\r\n!\t  a\u200b",
    "<pad><bos><eos>",
    "Ἀριστοτέλης 語 مرحبا 👩🏿‍💻",
    "hello" * 600,
    "".join(map(chr, range(256))),
]


@pytest.mark.parametrize("backend", ["reference", "hf"])
def test_tokenizer_round_trip(backend, tmp_path):
    if backend == "hf":
        pytest.importorskip("tokenizers")
    tok = train_tokenizer(iter(CORPUS), 300, backend)
    assert 259 < tok.vocab_size <= 300
    assert list(tok.vocabulary().values())[:3] == ["<pad>", "<bos>", "<eos>"]
    path = tmp_path / "tokenizer.json"
    tok.save(path)
    restored = load_tokenizer(path)
    assert restored.backend == backend
    corpus = CORPUS + SAMPLES
    batch = restored.encode_batch(iter(corpus))
    assert batch == [tok.encode(s) for s in corpus]
    for text, ids in zip(corpus, batch, strict=True):
        assert all(3 <= i < tok.vocab_size for i in ids)
        assert b"".join(tok.token_bytes(i) for i in ids) == text.encode()
        assert restored.decode([0, 1, *ids, 2], errors="strict") == text
        view = restored.inspect(text)
        assert view["ids"] == ids
        assert view["decoded"] == text
        assert sum(view["frequencies"].values()) == len(ids)
        assert len(view["pieces"]) == len(ids)
        assert view["compression"] == (len(text.encode()) / len(ids) if ids else 0)
    assert restored.frequencies(corpus) == Counter(i for row in batch for i in row)


def test_determinism_and_stable_serialization(tmp_path):
    first = ByteBPE.train(CORPUS, 300)
    second = ByteBPE.train(reversed(CORPUS), 300)
    first.save(tmp_path / "a")
    second.save(tmp_path / "b")
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes()
    assert first.merges == ByteBPE.load(tmp_path / "b").merges
    with pytest.raises(ValueError, match="merge"):
        ByteBPE([(259, 257)])  # self-reference


def test_count_overlapping_but_replace_left_to_right():
    # "aa" has four adjacent occurrences, more than the three "zz" pairs.
    tok = ByteBPE.train(["aaaaa", "zz", "zz", "zz"], 260)
    assert tok.merges == ((100, 100),)
    assert tok.encode("aaaaa") == [259, 259, 100]
    assert tok.inspect("aaaaa")["steps"] == [{"left": 100, "right": 100, "id": 259, "count": 2}]
    assert ByteBPE.train(["ba", "ab"], 260).merges == ((100, 101),)
    assert ByteBPE.train(["x", "y"], 260).vocab_size == 259


def test_incremental_trainer_matches_brute_force():
    rng = random.Random(12)
    docs = ["".join(rng.choices("abc", k=rng.randint(1, 20))) for _ in range(60)]
    tok = ByteBPE.train(docs, 315)
    rows = [ByteBPE().encode(doc) for doc in docs]
    for token, learned_pair in enumerate(tok.merges, start=259):
        counts = Counter(p for row in rows for p in pairwise(row))
        pair = min(counts, key=lambda p: (-counts[p], p))
        assert pair == learned_pair
        for row in rows:
            for i in range(len(row)):
                if tuple(row[i : i + 2]) == pair:
                    row[i : i + 2] = [token]
    assert tok.encode_batch(docs) == rows
    trace = tok.inspect(" ".join(docs))
    assert len(trace["bytes"]) - sum(s["count"] for s in trace["steps"]) == len(trace["ids"])


def test_bytes_validation_and_limits():
    tok = ByteBPE()
    assert tok.encode("é") == [198, 172]
    assert tok.decode([198]) == "�"
    with pytest.raises(UnicodeDecodeError):
        tok.decode([198], errors="strict")
    for invalid in (-1, 259):
        with pytest.raises(ValueError):
            tok.token_bytes(invalid)
    for invalid_size in (258, 65537):
        with pytest.raises(ValueError):
            ByteBPE.train(["ab"], invalid_size)
    with pytest.raises(ValueError, match="nonempty"):
        ByteBPE.train([""], 300)
    with pytest.raises(ValueError, match="4 MiB"):
        ByteBPE.train(["é" * (2**21 + 1)], 300)


def test_native_interop(tmp_path):
    import json

    tokenizers = pytest.importorskip("tokenizers")
    tok = train_tokenizer(CORPUS, 320, "hf")
    path = tmp_path / "fast.json"
    tok.save(path)
    native = tokenizers.Tokenizer.from_str(json.loads(path.read_text())["native"])
    text = "Now, 世界! <eos>\n"
    assert native.decode([i - 3 for i in tok.encode(text)]) == text
