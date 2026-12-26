"""Single-sequence decoding with separate model and sampler probabilities."""

import codecs
import math
from collections.abc import Iterable, Iterator

import torch

from neurocore.models import Decoder
from neurocore.tokenizer import Tokenizer


def _validate(temperature: float, top_k: int, top_p: float, penalty: float) -> None:
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("repetition_penalty must be finite and positive")


def _distribution(
    logits: torch.Tensor,
    seen: set[int],
    blocked: tuple[int, ...],
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
) -> torch.Tensor:
    """Map CPU double logits to a categorical distribution in vocabulary order."""
    scores = logits.clone()
    if seen and repetition_penalty != 1:
        ids = list(seen)
        prior = scores[ids]
        scores[ids] = torch.where(prior < 0, prior * repetition_penalty, prior / repetition_penalty)
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite model or adjusted logits")
    scores[list(blocked)] = -torch.inf
    probs = torch.zeros_like(scores)
    if temperature == 0:
        probs[scores.argmax()] = 1
        return probs

    # A stable sort gives tied candidates priority in ascending token ID order.
    ordered, ids = torch.sort(scores, descending=True, stable=True)
    if top_k:
        ordered, ids = ordered[:top_k], ids[:top_k]
    scaled = (ordered - ordered[0]) / temperature
    weights = scaled.softmax(0)
    if top_p < 1:
        # Retain the first token reaching the threshold, always keeping at least one.
        n = int(torch.searchsorted(weights.cumsum(0), top_p)) + 1
        weights, ids = weights[:n], ids[:n]
        weights = weights / weights.sum()
    probs[ids] = weights
    return probs


def stream(
    model: Decoder,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    seed: int = 42,
    stop_tokens: Iterable[int] | None = None,
    use_cache: bool = False,
) -> Iterator[dict]:
    """Yield one event per sampled ID, including terminal IDs, with UTF-8 text deltas."""
    _validate(temperature, top_k, top_p, repetition_penalty)
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if model.training:
        raise ValueError("call model.eval() before generation")
    if model.config.vocab_size != tokenizer.vocab_size:
        raise ValueError("model and tokenizer vocabulary sizes differ")
    stop = {tokenizer.eos_id}
    if stop_tokens is not None:
        for token_id in stop_tokens:
            if type(token_id) is not int or not 0 <= token_id < tokenizer.vocab_size:
                raise ValueError("stop_tokens must contain valid token IDs")
            stop.add(token_id)

    device = next(model.parameters()).device
    rng = torch.Generator(device="cpu").manual_seed(seed)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    history = [tokenizer.bos_id, *tokenizer.encode(prompt)]
    seen = set(history)
    blocked = (tokenizer.pad_id, tokenizer.bos_id)
    context = model.config.context
    cache = None
    for step in range(max_new_tokens):
        with torch.inference_mode():
            if len(history) > context:
                # Dropping a prefix changes positions and hidden states in every layer.
                cache = None
            window = history[-context:] if cache is None else history[-1:]
            ids = torch.tensor([window], dtype=torch.long, device=device)
            if use_cache:
                logits, cache = model.cached(ids, cache)
            else:
                logits = model(ids)
            scores = logits[0, -1].to(device="cpu", dtype=torch.float64)
            probs = _distribution(
                scores, seen, blocked, temperature, top_k, top_p, repetition_penalty
            )
            if temperature == 0:
                token = int(probs.argmax())
            else:
                token = int(torch.multinomial(probs, 1, generator=rng))
            raw = scores.softmax(0)
            top = raw.argsort(descending=True, stable=True)[:5].tolist()
            done = token in stop or step + 1 == max_new_tokens
            piece = b"" if token in stop else tokenizer.token_bytes(token)
            event = {
                "id": token,
                "text": decoder.decode(piece, final=done),
                "probability": raw[token].item(),
                "sampling_probability": probs[token].item(),
                "top": [{"piece": tokenizer.display(i), "probability": raw[i].item()} for i in top],
            }
        yield event
        if done:
            break
        history.append(token)
        seen.add(token)


def generate(model: Decoder, tokenizer: Tokenizer, prompt: str, **kwargs) -> str:
    """Return the completion only. Input and output text are never retokenized together."""
    return "".join(row["text"] for row in stream(model, tokenizer, prompt, **kwargs))
