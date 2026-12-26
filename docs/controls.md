# Full-training bigram controls

The primary comparison uses the [original additive bigram](evaluation.md) with α = 0.1. Two supplementary controls test whether the result depends on that smoothing choice. Every model counts the entire packed training stream once. BOS and EOS participate, including the transition from one document’s EOS to the following BOS.

## Three probability models

For a previous token *x* and target *y*, write *c(x,y)* for the pair count, *n(x)* for the number of transitions out of *x*, and *V* for vocabulary size.

Both additive models use

```text
P(y | x) = (c(x,y) + α) / (n(x) + Vα)
```

- `bigram` keeps α = 0.1 for continuity with the prior study.
- `tuned_bigram` selects α from 0.001, 0.003, 0.01, 0.03, 0.1 and 0.3.

The `discount_bigram` control uses interpolated absolute discounting with a Kneser–Ney continuation distribution. Define *t(x)* as the number of distinct successors of *x*, *r(y)* as the number of distinct predecessors of *y*, and *K* as the total number of distinct training pairs. A fixed pseudocount ε = 0.01 per vocabulary item gives a finite loss even when the target was absent from training.

```text
q(y)     = (r(y) + ε) / (K + Vε)
P(y | x) = max(c(x,y) − D, 0) / n(x) + D t(x) q(y) / n(x)    when n(x) > 0
P(y | x) = q(y)                                                 otherwise
```

The selected discount *D* comes from 0.1, 0.25, 0.4, 0.55, 0.7, 0.8 and 0.9. Each observed pair releases exactly *D* counts, so the interpolation term restores total probability to one. This variant uses a single discount across counts and a smoothed continuation distribution. See [Kneser and Ney (1995)](https://doi.org/10.1109/ICASSP.1995.479394).

## Selection and scoring

Fit all counts on training data alone. Within each fixed grid select the smallest mean negative log probability over **all** validation targets, breaking exact ties in favor of the lower parameter. Freeze these choices before accessing the fresh test stream. All three controls score the same targets as Micro. Each receives just the immediately preceding token.

```python
from neurocore.evaluation.controls import fit_controls

controls = fit_controls(train_ids, validation_ids, vocab_size=2048)
validation_record = controls.selection
# After freezing all selections, including the decoder checkpoints
losses = controls.nll(fresh_ids)
```

[Implementation](../src/neurocore/evaluation/controls.py) returns ordered arrays of float64 losses in nats. Element *i* predicts ID *i+1* from ID *i*. Compute perplexity by exponentiating the mean across all targets. Training tables use storage proportional to *V + K*, with additional linear buffers for the ordered token streams. [Tests](../tests/test_controls.py) check normalization, the continuation formula, additive equivalence, unseen contexts, strict token validation, 16-bit IDs and tie handling.
