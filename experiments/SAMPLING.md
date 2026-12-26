# Matched sampling protocol

Use the three archived full-pass models and train six new models from the same initializations. Use the full-pass settings and the final 4,103rd update for every run. Each update contributes 256 targets except the last, which contributes 208. No tuning or early selection. Verify every learning rate and target count, initial validation parity and tokenizer and corpus hashes.

- **Shuffled** uses a random permutation of 8,205 aligned complete windows and the 80-target tail.
- **Aligned draws** samples those 8,205 full windows with replacement, then includes the same 80-target tail. This is the primary comparison of replacement at fixed boundaries.
- **Random starts** draws 8,206 windows independently from all valid starts with replacement, matching the original random-window sampler. Only the first 80 labels count in the last window. This secondary comparison changes the window alignment as well as coverage.

Measure cross-entropy on 500 newly reserved stories starting at source row 5,520, excluding all earlier data. Compute pooled perplexity and bits per byte for each fixed model. Primary difference is shuffled minus aligned mean loss in nats per target, paired by seed and story. Report all three seeds, plus conditional bootstrap intervals from 50 blocks of ten stories as in the full-pass study. Compare random starts and the prior bigram controls secondarily. Measure seen positions and coverage, training diagnostics and diversity. Generate exactly one response per fixed prompt, seed and model using the committed [settings](sampling.yaml), with decoding seed 8100 + 100 × (training seed − 42) + zero-based prompt index. See the [blinded rubric](../docs/blind-rubric.md).
