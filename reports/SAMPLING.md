# Does shuffling improve Micro at a fixed training budget?

**Shuffling gave Micro a small, consistent advantage in next-token prediction.** On a new set of 500 TinyStories, it reduced mean perplexity by **1.18%** relative to random window starts and **1.01%** relative to random draws from the same window grid. It led both alternatives at each of three seeds. Every run used exactly 1,050,320 training targets, 4,103 optimizer updates and the same learning rate at every update.

**Story quality is less clear.** Three blinded AI reviewers gave shuffled training 2.34 out of 8, compared with 2.26 for random starts and 2.06 for aligned draws. The gap between shuffling and random starts was inconclusive. No sampler produced consistently coherent stories. The review covered 108 continuations and included no human ratings.

[Protocol](../experiments/SAMPLING.md) · [Raw measurements](raw/sampling/summary.json) · [Blinded score analysis](raw/sampling/review.json) · [Chart as PNG](figures/sampling.png) · [Checkpoint guide](../docs/sampling-checkpoints.md)

![Training curves, test perplexities for all nine models, blinded ratings and paired score differences](figures/sampling.svg)

## Same learning rates, different examples

Each cell under a seed gives fresh-test perplexity at the final update. Lower is better. The last three columns average across the same three seeds. Validation uses the full official validation subset. The standard deviations describe variability across initializations and their associated sampling orders.

| Training rule | Seed 42 | Seed 43 | Seed 44 | Test mean ± SD | Test nats/target | Test bits/byte | Validation perplexity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shuffled once | [25.010](raw/sampling/full-42/score.json) | [24.543](raw/sampling/full-43/score.json) | [24.523](raw/sampling/full-44/score.json) | **24.692 ± 0.276** | **3.20643** | **1.29120** | **24.191** |
| Aligned draws | [25.085](raw/sampling/aligned-42/score.json) | [24.990](raw/sampling/aligned-43/score.json) | [24.758](raw/sampling/aligned-44/score.json) | 24.944 ± 0.168 | 3.21662 | 1.29530 | 24.323 |
| Random starts | [25.342](raw/sampling/random-42/score.json) | [24.720](raw/sampling/random-43/score.json) | [24.896](raw/sampling/random-44/score.json) | 24.986 ± 0.320 | 3.21825 | 1.29596 | 24.379 |

We trained the six replacement models from scratch and reused the three shuffled checkpoints from the [one-pass study](FULL.md). Those identical weights scored 29.41 on the previous holdout and 24.69 here. **The test stories changed.** Comparing these two numbers would overstate the effect of changing how we sample training examples.

On this same new test, full-training bigrams scored **41.92** with add-0.1 smoothing, **38.21** with the previously selected add-0.01 smoothing and **35.97** with interpolated discounting at D = 0.55. Even the weakest of the nine decoders beat the strongest of these controls. All three bigrams counted every training transition once. We kept their previous hyperparameters fixed.

### How consistent was the gap?

Negative differences favor the first method. The primary comparison fixes window boundaries and varies replacement. The paired intervals resample the 500 test stories in blocks, holding the models fixed.

| Test loss difference, nats per target | Seed 42 | Seed 43 | Seed 44 | Mean | 95% interval | Blocks favoring first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shuffled minus aligned draws | −0.00299 | −0.01805 | −0.00954 | **−0.01019** | [−0.01408, −0.00641] | 39/50 |
| Shuffled minus random starts | −0.01317 | −0.00719 | −0.01511 | −0.01182 | [−0.01657, −0.00668] | 34/50 |
| Aligned draws minus random starts | −0.01017 | +0.01086 | −0.00558 | −0.00163 | [−0.00527, +0.00227] | 24/50 |

The two replacement methods traded places across seeds. Their interval includes zero. At this budget the evidence for covering all the training positions is stronger than the evidence for choosing one type of random window boundary.

The short validation trace in panel A illustrates a practical risk. At step 4,103 the 4,096-target monitoring prefix ranked random starts first (3.1202 nats), aligned draws second (3.1219) and shuffling last (3.1292). The full 112,130-target validation set agreed with the fresh test and reversed that ranking. We fixed the endpoint in advance. For differences this small, use the complete validation split when choosing a training recipe.

## Budget and observed coverage

Every model processed exactly **1,050,320** valid labels. The six new runs trained on a total of 6,301,920 presentations. Including the three archived shuffled runs, the comparison covers 9,452,880 presentations. All share one corpus. The number of unique positions below counts distinct transition offsets in that corpus for each run.

| Sampler | Seed 42 | Seed 43 | Seed 44 | Mean coverage |
| --- | ---: | ---: | ---: | ---: |
| Shuffled | 1,050,320 | 1,050,320 | 1,050,320 | 100.00% |
| Aligned draws | 662,352 | 665,808 | 657,232 | 63.01% |
| Random starts | 660,351 | 654,966 | 662,287 | 62.76% |

The coverage gap was large even though the learning rates matched exactly. Of the 8,206 windows per random-start run, only 68, 74 and 71 respectively began at a multiple of 128. The two replacement methods therefore had similar average coverage and very different context boundaries. The [schedule audit](raw/sampling/coverage.json) gives all counts, fingerprints and terminal state checks.

### Where did repeated draws help?

We scored the same 512 complete training windows for every model. We selected them uniformly without replacement with seed 2027, independently of training. Within each seed we grouped their target positions by the number of times the replacement sampler had visited them. Shuffling visited every position exactly once. These are **training diagnostics**. They are excluded from the test estimates above.

| Replacement method | Visits under replacement | Position and seed pairs | Shuffled loss | Replacement loss | Shuffled minus replacement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aligned draws | 0 | 73,088 | 3.2554 | 3.3280 | −0.0726 |
| Aligned draws | 1 | 72,064 | 3.2520 | 3.2475 | +0.0045 |
| Aligned draws | 2 or more | 51,456 | 3.2841 | 3.1970 | +0.0870 |
| Random starts | 0 | 72,964 | 3.2532 | 3.3278 | −0.0745 |
| Random starts | 1 | 70,562 | 3.2583 | 3.2713 | −0.0130 |
| Random starts | 2 or more | 53,082 | 3.2778 | 3.2125 | +0.0653 |

Both replacement methods fit repeated positions better and skipped positions worse than their paired shuffled model. For example, aligned draws gained 0.0870 nats on repeats and lost 0.0726 on skipped positions. This is consistent with a tradeoff between fitting repeated material and covering new material. The [diagnostic](../src/neurocore/evaluation/exposure.py) scores aligned windows throughout. Varying context and the order of updates could also affect the gaps. These measurements cannot identify a unique mechanism for the test result.

## Blinded story quality

All three separate AI reviewers rated each of 108 continuations. We froze **three sheets containing 324 item reviews** in commit `969b11d` before revealing the key. Every judgment includes four integer scores from 0 to 2, an unfinished-ending flag and a written reason. The totals are out of eight. Higher scores are better.

| Sampler | Prompt fit | Coherence | Readability | Freedom from repetition | Total / 8 | Cutoff flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shuffled | 0.324 | 0.130 | 0.204 | 1.685 | **2.343** | 66.7% |
| Aligned draws | 0.241 | 0.046 | 0.102 | 1.667 | 2.056 | 84.3% |
| Random starts | 0.287 | 0.074 | 0.241 | 1.657 | 2.259 | 82.4% |

| Contrast | Mean difference / 8 | Prompt bootstrap 95% interval | Wins / ties / losses for first method |
| --- | ---: | ---: | ---: |
| Shuffled minus aligned draws | +0.287 | [+0.083, +0.500] | 20 / 6 / 10 |
| Shuffled minus random starts | +0.083 | [−0.250, +0.407] | 17 / 3 / 16 |
| Aligned draws minus random starts | −0.204 | [−0.481, +0.130] | 9 / 8 / 19 |

The strongest comparison for shuffling was against draws from the same aligned grid. All three reviewers gave shuffled responses a higher mean score than aligned draws, and the direction was the same for all three training seeds. For random starts the difference from shuffling was small and the interval crossed zero. Random starts scored slightly higher on readability. These intervals resample just 12 prompts with the checkpoints and reviewers held fixed. Small shifts in the prompt mix could change the ranking.

The scores are low in absolute terms. Most credit came from avoiding repetitive loops. The first three dimensions together averaged **0.66/6** for shuffled, **0.39/6** for aligned draws and **0.60/6** for random starts. Text can change topics constantly without repeating a phrase. That can earn repetition credit even if the plot collapses. No method produced reliably coherent stories.

### Agreement and concrete failure cases

| Dimension | Exact pairwise agreement | Mean linear-weighted κ |
| --- | ---: | ---: |
| Prompt fit | 85.2% | 0.641 |
| Coherence | 90.7% | 0.361 |
| Readability | 87.7% | 0.619 |
| Freedom from repetition | 87.3% | 0.630 |

Exact agreement averaged 87.7%. Coherence ratings clustered near zero. This helps explain why reviewers often agreed exactly on coherence while the chance-adjusted κ was only 0.361. Reviewers were separate AI contexts from the same family, so their errors may be correlated. The scores should be treated as an AI assessment. No human ratings were collected.

- The largest disagreement was the random-start model at seed 44, prompt `opening-1`, sample index 96. A ball was described as “very careful” before the story switched to an unnamed “he” and a trap. Reviewers assigned totals of 2, 5 and 3. They gave different amounts of credit for a possible protagonist and an attempted sequence of actions.
- In the shuffled model’s seed 42 response to the basket-of-apples prompt, the text included “She started to rain” and lost track of the basket. It received 1, 1 and 3. A lack of loops was insufficient for a successful continuation.
- For the aligned seed 42 response to the duck dialogue, the opening “It is all sumpedients” led into a toy description. No clear reason for sadness emerged. The reviewers assigned 2, 0 and 1.

The [prompt-by-prompt review](STORY_REVIEW.md) includes every continuation, every score and the reasons. The [unmasked results](raw/sampling/review.json) include means by reviewer, seed and prompt. [Frozen packet and rating files](raw/sampling/blind/) preserve the original evidence. Anyone planning a new blind review should receive only the standalone review form and avoid the answer key or example texts.

### Repetition and stopping

| Method | Ended with EOS | Distinct token trigrams across samples | Repeated trigrams within a sample |
| --- | ---: | ---: | ---: |
| Shuffled | 3/36 | 1,792 / 2,211 | 41 / 2,211 |
| Aligned draws | 1/36 | 1,847 / 2,223 | 44 / 2,223 |
| Random starts | 1/36 | 1,806 / 2,226 | 51 / 2,226 |

Across all samplers, 103 of 108 continuations reached the 64-token limit without an end token. A reader can still see a plausible ending when the final token happens to finish a sentence, so cutoff flags and EOS counts measure different things. Trigram diversity was highest for aligned draws, which received the lowest mean quality score. The [token sequences and continuations](raw/sampling/samples.json) illustrate why diversity alone is a poor proxy for plot coherence.

## Experimental design

The earlier [one-pass study](FULL.md) compared a 500-update decoder using random windows with a 4,103-update decoder trained on shuffled windows. Budget, learning-rate trajectory, coverage and context boundaries all changed together. This study isolates sampling at the longer budget.

We fixed the [protocol](../experiments/SAMPLING.md), [configuration](../experiments/sampling.yaml), [prompts](../experiments/blind_prompts.json) and [review rubric](../docs/blind-rubric.md) in commit `b7a2cc8` before fitting the two new groups. All reported runs use the final update, even when the lowest monitored validation loss occurred earlier. The original three shuffled checkpoints were reused at their frozen weight hashes. The six replacement models started from random weights. All three methods use initialization seeds 42, 43 and 44.

### Training controls

Each Micro decoder has 3,475,712 parameters, four width-256 blocks, four query and two KV heads, context 128, RoPE, RMSNorm, SwiGLU, dropout 0.1 and tied embeddings. The runs share a fitted 2,048-ID ByteLevel BPE tokenizer and identical packed streams. Tokenizer fitting used 4,000 training documents only. Training uses 4,500 stories, validation uses 500 official validation stories. See the [training manifest](raw/sampling/full-42/dataset.json).

AdamW used β₁ = 0.9, β₂ = 0.95, weight decay 0.01, clipping at 1 and a 25-update warmup to 0.0005. Cosine decay reached 0.00005 at update 4,103. Every run consumed 256 valid labels in each of 4,102 updates and 208 in the last, where 48 padded positions were ignored. This gives 1,050,320 presentations per run. We validated every 200 updates on a 4,096-target prefix and at completion. Full validation covers 112,130 targets.

| Training rule | First 8,205 windows | Final 80 labels | Question |
| --- | --- | --- | --- |
| Shuffled | Permute aligned 128-target windows once | Fixed tail | Reference for full coverage |
| Aligned draws | Sample with replacement from the same grid | Same fixed tail | What happens when repeated draws replace coverage? |
| Random starts | Draw uniformly from all valid starts with replacement | First 80 labels from one extra random window | How does the original sampler perform at the same budget? |

The [sampler](../src/neurocore/data/epoch.py) uses its own seeded generator, independent of dropout. Full versus aligned draws is the primary comparison. Random starts also change the set of context boundaries. Overlapping windows may show a target after different lengths of preceding text. Coverage counts **positions** in the packed stream. Equal token pairs at two distinct positions count separately. Sampling with replacement naturally reaches about 63% of positions in this budget. For a grid of N complete blocks, the expected fraction reached in N draws is 1 − (1 − 1/N)ᴺ. The shared partial tail adds 80 labels.

The [independent audit](../scripts/audit_sampling.py) reconstructed all schedules and checked every batch, label, padding slot and per-step target counter. It checked the original random sampler against the offset draws, compared optimizer and scheduler progress and hashed the sequence of learning rates. Within each seed we verified identical initial validation loss and terminal CPU generator state. These checks support matched initialization and randomness consumption. They do not directly record every hidden activation or dropout mask. The [audit results](raw/sampling/coverage.json) contain hashes and per-run counts.

All runs used CPU FP32 on an AMD EPYC 7763 with one PyTorch thread per run. The six new training processes shared a four-core quota. The earlier three ran concurrently in a separate session. Timing comparisons would confound sampler choice with host contention, so throughput is available in the logs but is outside the primary analysis.

### Fresh evaluation and uncertainty

We retained the [pinned TinyStories revision](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) by Eldan and Li, listed under CDLA-Sharing-1.0. We matched the source hashes and previously packed holdout, then reserved the next 500 unique stories at zero-based train-source indices 5,520 through 6,019. None overlapped the preceding 6,022 documents exactly. The largest casefolded word-trigram Jaccard similarity across 3,011,000 new-to-prior pairs was 0.153. Within the new set the maximum was 0.123. The audit cannot exclude paraphrases or shared templates. This contiguous sample may differ from other parts of TinyStories. See the [fresh manifest](raw/sampling/holdout.json) and [selection procedure](../docs/sampling_holdout.md).

The [frozen selections](raw/sampling/selection.json) identify all nine endpoints, the rubric, prompt list and prior bigram parameters. Each model scored the same 126,510 targets, covering 453,241 UTF-8 text bytes. We scored every ID following the first BOS, including EOS and later BOS labels, using disjoint 128-token windows with a masked final partial window. All losses are in nats. Perplexity is exp(total negative log likelihood / valid target count) for each model. Bits per byte divide total negative log likelihood by ln(2) times the byte count. We report arithmetic means and sample standard deviations across the three seed-specific metrics.

For text loss, we averaged per-target losses across seeds, grouped targets by the story containing their label and used [50 blocks of ten adjacent stories](raw/sampling/blocks.json). Each of 10,000 paired resamples drew 50 blocks with replacement and divided the summed loss difference by the resampled target count. For ratings we resampled 12 prompts with replacement, retaining all training seeds and reviewers for each prompt. Both percentile intervals use seed 2027 and the 2.5th and 97.5th percentiles. These intervals condition on a small set of fitted checkpoints and reviewers. Packed context sometimes crosses block boundaries. Only three independent training seeds are available, so neither type of interval measures generalization to future runs, domains or human readers. Secondary comparisons and training-position diagnostics are exploratory.

### Blinded assessment

The 12 prompts cover openings, dialogue, objects, cause and effect, resolution and unfamiliar settings. Each model produced one continuation per prompt with temperature 0.8, top-p 0.95, unrestricted top-k, no repetition penalty, KV caching and at most 64 new IDs. The decoding seed was fixed for each prompt and training seed across all three samplers. All 108 outputs were kept. Truncation was flagged by readers separately from scoring.

Three AI reviewers in fresh, separate contexts saw the same continuations under independently shuffled orders and unrelated six-digit IDs. They saw the story prompt, its criterion and the continuation. They did not receive treatment labels, model seeds, training metrics, the mapping key or one another's scores. Each assigned four 0–2 ratings and wrote an item-level reason. The primary score is the sum out of eight. We averaged the three reviewers’ scores for each item, then averaged over 36 paired prompt and seed cells per method. We retained ties and all disagreements. Pairwise exact agreement and linear-weighted Cohen’s κ are averaged over the three reviewer pairs. The [rating files](raw/sampling/blind/) and [score reconstruction](../scripts/blind_sampling.py) allow inspection of individual judgments.

The reviewers share an AI model family. Independent contexts reduce direct contamination, but shared preferences and failure modes can persist. This panel does not measure human preference. The analyst knew the experiment design. The blinding procedure applies to the rating stage. A separate offline form uses a fourth permutation for [human replication](../docs/review-page.md).

## Recommendation and release checks

Use a shuffled pass for this bounded 4,500-story experiment when the budget equals the length of the packed training set. It covered every position, led both replacement methods on held-out prediction at all three seeds and worked with the same optimizer schedule. The modest size of that advantage makes it unlikely to explain most of the gap between the earlier 500-step study and one full pass. Those studies also changed the number of updates and the learning-rate schedule.

For story writing, the result is more limited. Shuffling has a small advantage over aligned draws on this panel. Its comparison with random starts is unresolved. Character and object consistency remain poor for all three methods. An independent human panel using the [masked review form](../docs/review-page.md) could test whether readers share these judgments. A study with more seeds and several independently sampled evaluation sets would help estimate how much the prediction gap varies. Neither extension is included in the reported measurements.

After extracting the nine-checkpoint release, we verified all weight, data and tokenizer hashes. We regenerated all 108 continuations and reproduced every emitted ID and decoded string. Rescoring all nine models through the standard validation loop with a different batch size changed the mean loss by at most 1.73 × 10⁻⁸ nats per target. See the [verification log](raw/sampling/verification.json). The stand-alone checkpoint ZIP has SHA-256 digest `7e3b3c9feb5047a10e19d836271f4acbf3c1b3e5984f0faf4f39a79f1e9d9791`.

## Reproduction and downloads

The [scores](raw/sampling/summary.json), [review summary](raw/sampling/review.json), full per-step histories and anonymized packets are in the source release. From the extracted repository root, reproduce the analysis without training, network access after installation or checkpoint downloads.

```sh
uv sync --locked --extra hf
source .venv/bin/activate
python scripts/blind_sampling.py verify --output reports/raw/sampling
python scripts/plot_sampling.py
pytest -q
```

To verify the checkpoints without rerunning training, extract `NeuroCore-Micro-sampling.zip` into the repository root. See the [model card](../docs/sampling-checkpoints.md) for instructions. The nine-model archive omits optimizer state and raw text.

To retrain from scratch on a compatible CPU in a fresh checkout with the locked environment active, run the following. The first two commands reconstruct the archived shuffled reference and are unnecessary if those trusted local training directories, including resume state, already exist.

```sh
python scripts/train_full.py --prepare-only
python scripts/train_full.py
python scripts/sampling_holdout.py
python scripts/train_sampling.py
python scripts/evaluate_sampling.py --workers 3
python scripts/export_sampling.py --evidence artifacts/sampling
```

The default training schedule is sequential. To reproduce our launch pattern, start one process per arm and seed using, for example, `python scripts/train_sampling.py --arm aligned --seed 42` and repeat for `random` and seeds 43 and 44. Evaluate only after all runs finish. Both studies require PyTorch 2.8.0+cpu, the pinned tokenizer and exact reference fingerprints for the strict audit. Floating-point differences on another platform can break bitwise matching. Use the supplied archive to verify the published results in that case. The audit reads trusted local optimizer states. Use `--resume` on the evaluation command only to resume scoring after an existing freeze.

Evaluation produces the continuation panel and masked review packets. New reviews must be collected independently. Replaying the published reviews verifies the arithmetic without soliciting new judgments. To rate a new panel, separate the packets from the treatment key. Save one complete rating file per reviewer, in the schema in the [form guide](../docs/review-page.md), as `artifacts/sampling/blind/ratings-1.json` through `ratings-3.json`. Run `python scripts/blind_sampling.py freeze` before `python scripts/blind_sampling.py score`. A new assessment may differ even on identical continuations.
