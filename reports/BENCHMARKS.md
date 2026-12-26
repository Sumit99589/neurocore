# CPU latency and throughput

On this host, PyTorch scaled dot-product attention (SDPA) had **33.7% lower median latency** than the reference attention layer. Caching keys and values reduced median latency by **13.7%** for eight predictions after a 32-token prompt. Both comparisons showed appreciable variability. These observations apply to the measured shapes and hardware.

[Raw per-trial timings](raw/benchmark.json) · [Benchmark implementation](../src/neurocore/experiments/benchmark.py) · [End-to-end training and generation](README.md)

## Setup and scope

The benchmark used an AMD EPYC 7763 CPU, one PyTorch thread, Python 3.12.14 and PyTorch 2.8.0+cpu. We used FP32 eager execution, seed 42 and random weights for the [Smoke decoder](../configs/smoke.yaml) with dropout disabled. The model has 111,232 unique parameters. Synthetic inputs were generated before timing and held fixed across trials.

Each operation ran three warmups followed by 30 timed repetitions. The harness reversed the order on alternate rounds and measured elapsed wall time with a monotonic nanosecond timer. Every sample was retained. MAD is the median absolute deviation from the case median. Rates divide tokens per trial by median latency in seconds.

| Operation | Tokens per trial | Median ms | MAD ms | Min–max ms | Tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference attention | 512 | 1.654 | 0.408 | 1.005–7.778 | 309,547 |
| SDPA | 512 | 1.097 | 0.288 | 0.624–7.374 | 466,854 |
| Decoder forward + backward | 512 | 22.387 | 4.827 | 15.895–49.221 | 22,871 |
| Uncached decoding | 8 | 14.654 | 3.511 | 8.866–28.005 | 546 |
| KV-cached decoding | 8 | 12.642 | 2.950 | 6.502–42.526 | 633 |

![All latency samples on a logarithmic scale with per-operation medians and median absolute deviations](figures/benchmark.svg)

## Reading the measurements

**Attention.** One causal attention layer, including projections, operated on a batch of eight 64-token sequences of width 64 with four heads. Both paths used identical weights and inputs. The maximum absolute output difference was 5.59 × 10⁻⁹. SDPA finished sooner in 24 of 30 matched rounds. The ratio of reference to SDPA median latency was 1.51. This isolated measurement cannot predict the speedup of a full optimizer update.

**Training computation.** The forward and backward trial cleared gradients, computed logits for the same batch shape, evaluated cross-entropy and differentiated it. The trial excluded data sampling, clipping, optimizer updates, validation and checkpointing. For measured training throughput, use the [training logs](README.md#what-was-measured).

**Decoding.** Each trial started with an empty cache and included prompt processing. The initial prompt predicts the first ID. The next seven positions consumed a fixed suffix so both paths predicted on identical histories. The cached path recomputed only each new position after the prompt. Neither path crossed the 64-token context limit. The maximum absolute difference in next-token logits was 2.38 × 10⁻⁷. Both matched-output checks used relative tolerance 10⁻³ and absolute tolerance 10⁻⁴.

Cached decoding was faster in 22 of 30 matched rounds. Its largest observed latency, 42.526 ms, exceeded the uncached maximum of 28.005 ms. The median ratio of 1.16 compares the two case medians. The benchmark excludes tokenization, sampling, probability display and HTTP overhead. Compare rates only between cases with the same workload.

## Limitations and pending checks

Repeated trials in one process share hardware and memory state. We did not isolate the machine from other work. These ranges describe the observed trials and provide no guarantee about tail latency under load. Larger contexts, behavior after cache rollover, multiple independent processes, GPU timings and mixed-precision comparisons remain pending.

A separate [compilation smoke check](raw/compile-check/config.json) ran two CPU training updates on a one-layer width-32 model. Its [first update](raw/compile-check/metrics.jsonl) took 44.23 seconds including compilation. The second took about 4.02 milliseconds. These two steps verify execution only. They do not establish a speedup over eager mode.

## Reproduction

Use the project root. The benchmark writes JSON to standard output, so redirect it to a new location to preserve the original sample distribution.

```sh
mkdir -p artifacts
uv run --locked neurocore benchmark --config configs/smoke.yaml \
  --set train.threads=1 --set train.device=cpu --repeats 30 > artifacts/benchmark.json
uv run --locked python scripts/plots.py --only benchmark \
  --input-dir artifacts --output-dir artifacts/figures
```

To reproduce the independent compilation check, run the following command on a CPU host with a compatible compiler.

```sh
uv run --locked neurocore train --config configs/smoke.yaml \
  --set train.run=compile-check --set train.device=cpu --set train.compile=true \
  --set train.threads=1 --set train.steps=2 --set train.batch_size=1 \
  --set train.validation_tokens=128 --set train.sample_every=0 \
  --set model.layers=1 --set model.dim=32 --set model.hidden=64 --set model.context=16
```
