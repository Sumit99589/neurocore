# Microbenchmarks

Run from the repository root. This uses random inputs and freshly initialized weights. No checkpoint or dataset is required.

```bash
mkdir -p artifacts
uv run neurocore benchmark --config configs/smoke.yaml --repeats 10 \
  --set train.device=cpu --set train.threads=2 > artifacts/smoke-benchmark.json
```

The JSON contains the supplied configuration, effective model, seed, parameter count, hardware and library versions, Git revision when available, numerical parity checks and raw samples. Eager FP32 is required. Dropout is disabled. Model weights and inputs are drawn from a private CPU RNG context seeded by `seed` before transfer. The original CPU RNG and thread count are restored upon return.

## What each trial measures

| Case | Timed work | Throughput numerator |
| --- | --- | --- |
| `attention_reference` | First-layer attention projections, optional rotation, head expansion, explicit causal mask, softmax, weighted sum and output projection | Batch × context |
| `attention_sdpa` | Same weights, inputs and inference scope using PyTorch SDPA with causal dispatch | Batch × context |
| `forward_backward` | Enter training mode, clear gradients, run the decoder on one synthetic batch, compute shifted cross-entropy, backpropagate, restore evaluation mode | Batch × context |
| `decode_uncached` | One sequence with an initial prefix, repeating inference on each longer prefix | Number of next-token predictions |
| `decode_cached` | Same prefix and forced suffix, storing keys and values during prefill and processing one new ID at a time | Number of next-token predictions |

The two attention modules receive identical random features and, when applicable, precomputed rotary tables. The full decoder uses the configured backend. No optimizer, data loading, weight update, gradient accumulation or clipping is timed. Decode starts with the smaller of 32 tokens and half the context, rounded down. It includes that first prediction and up to seven more, stopping at the context boundary. Each trial starts with an empty cache. Both paths process the same preselected token trajectory, avoiding differences caused by sampling. Decode includes assembling the final-position logits across predictions. For end-to-end generation throughput with actual sampling and UTF-8 decoding, use `neurocore evaluate`.

Before timing, both pairs must agree within float32 tolerances. The report records maximum absolute output differences. Each case has three warmups. Measured trials interleave all five cases and reverse their order every round. The timer is Python's monotonic high-resolution `perf_counter_ns`. CUDA and MPS synchronize before starting and before stopping it. CPU work is synchronous.

## Interpreting the result

For each case `samples_ms` contains all timed trials. `median_ms` is the sample median, `mad_ms` the median absolute deviation around that median and `tokens_per_sec` the throughput derived from median latency. Compare only matching cases with identical workloads and hardware. In particular, attention throughput counts input positions while decode throughput counts predictions. Shared-machine scheduling, thread contention, device clocks, and PyTorch's SDPA dispatch affect measurements. This suite measures steady-state latency for one process and excludes startup and transfer of inputs to the device. It cannot establish model quality, peak throughput, maximum context scalability or performance once a cache must slide. Increase repetitions and repeat in fresh processes on an idle machine before drawing conclusions about small differences.
