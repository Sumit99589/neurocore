# Autoregressive generation

After training the smoke model, reproduce a greedy completion and a seeded sample.

```bash
uv run neurocore generate --prompt "Once upon a time" --temperature 0 --max-new-tokens 48
uv run neurocore generate --checkpoint runs/smoke/best --prompt "A small bird" \
  --seed 42 --temperature 0.8 --top-k 40 --top-p 0.92 --repetition-penalty 1.1
```

The CLI echoes the prompt, then prints UTF-8 deltas as they arrive. The Python API returns the completion alone. `load_checkpoint` pairs a model in evaluation mode with the vocabulary saved alongside its weights.

```python
from neurocore.generation import generate, stream
from neurocore.training import load_checkpoint

model, tok = load_checkpoint("runs/smoke/best", device="cpu")
completion = generate(model, tok, "A small bird", seed=42)
for row in stream(model, tok, "A small bird", seed=42):
    print(row["id"], repr(row["text"]), row["probability"], row["top"])
```

## Decoding rule

The model receives BOS followed by the encoded prompt. At each step its input window holds at most the most recent `context` IDs. The repetition penalty uses the full prompt and generated history, including IDs outside this window.

For a next-token logit $z_i$ and positive repetition penalty $r$, adjust each previously seen ID once. Set $s_i=z_i/r$ when $z_i\ge 0$ and $s_i=r z_i$ otherwise. Leave unseen logits unchanged. Values above one discourage repetition. Exclude PAD and BOS. At temperature zero choose the largest remaining score, breaking ties by smaller ID.

For temperature $T>0$, keep the highest $k$ scores with ties resolved in ascending ID order. Zero disables the cutoff. Compute

$$q_i=\frac{\exp((s_i-\max_j s_j)/T)}{\sum_j\exp((s_j-\max_j s_j)/T)}$$

over retained IDs. Top-p sampling keeps the shortest descending prefix with total mass at least $p\in(0,1]$, including the threshold-crossing ID. Renormalize and sample once with a private seeded CPU generator. The model runs on the selected device. Sampler arithmetic uses CPU float64. Exact reproducibility requires matching weights, tokenizer, hardware, libraries and settings. Numerically close logits can produce different discrete outputs.

## Event semantics

* Each event carries one sampled `id`. `probability` is its original model probability $\operatorname{softmax}(z)_i$. The five entries in `top` use this same unmodified distribution, including structural IDs. The selected ID can fall outside the top five. `sampling_probability` includes all filters and equals one for greedy decoding.
* `text` contains only newly decoded characters. It can be empty while awaiting further UTF-8 bytes. At termination an incomplete sequence flushes as U+FFFD. Concatenate deltas in order.
* EOS always stops generation. Additional integer IDs in `stop_tokens` or `--stop-tokens` also terminate it. The terminal event is counted as a model prediction and omits the stop token's bytes from the completion. The token budget includes this event. A zero budget produces no events.
* `use_cache=True` or `--use-cache` reuses past layer keys and values until the context is full. Whenever truncation drops a prefix, the decoder recomputes the whole shifted window to preserve the uncached position and hidden-state semantics. This simple cache consequently offers little benefit once the window starts sliding.

The implementation prioritizes inspection of one sequence at a time. Sampling transfers a full vocabulary vector to the CPU per step and sorts it for inspection. This overhead is included in end-to-end generation timings.
