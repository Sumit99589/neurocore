# Verification record

The local verification host ran Linux x86-64, Python 3.12.14, uv 0.13.9, torch 2.8.0+cpu and Node 24.22.3. It exposed an AMD EPYC 7763 with a four-core quota and 16 GiB memory limit. No CUDA or MPS device was available.

| Check | Observed outcome |
| --- | --- |
| Fresh archive extraction, Python sync with HF extra, npm ci | Installed successfully |
| `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 pytest -q` with HF extra | 75 passed, 3 skipped after the Micro study. One deprecation warning in the Starlette test client about an AnyIO alias |
| Network test using the bounded TinyStories prefix | 1 passed in a separate opt-in run |
| Ruff lint and format | Passed |
| TypeScript and Vite production build | Passed |
| Chromium Playwright tests | 5 passed against actual FastAPI responses, including mobile navigation |
| 100-update synthetic smoke rerun | Validation loss reproduced at 0.45633256414918627 nats and the final Safetensors file matched the published SHA-256 |
| Resume regression | CPU parameters and training losses match after pause and resume |
| CPU distributed training | Two Gloo processes, gradient accumulation 2, pause after update 2, completed at 4 |
| CPU compilation | Two compiled updates completed, including validation and a saved checkpoint |
| TensorBoard and W&B | Event file created for the TinyStories probe. Two offline W&B updates completed without remote sync |
| Archived fixture weights | All three load, match their SHA-256 cards and reproduce validation loss within tolerance |

The offline suite excludes the bounded network test, the full TinyStories stream and CUDA FP16 training. Without the optional HF extra, two additional tokenizer tests skip. Full-corpus streaming and training, accelerator behavior, online W&B, publication, and remote CI execution remain unverified. Python 3.11 is included in CI but local measurements use 3.12.

## Micro study checks

We independently streamed the pinned TinyStories prefix twice, verified exact equality of both source files and confirmed that no previous probe story re-entered the partitions. All three selected checkpoints passed a sampler-state and ordered-pair digest audit. Independent dense NumPy transition counts and score arithmetic agreed with the archived metrics to within 5 × 10⁻¹⁶ across 136 comparisons. See the [audit results](../reports/raw/micro/independent_audit.json). Each exported checkpoint reproduced its recorded opening prompt completion after extraction.

## Sampling comparison

The [latest study](../reports/SAMPLING.md) includes all nine per-update histories, reconstructed window counts, ratings and paired interval checks. The offline suite with the HF extra passed 149 tests and skipped the three opt-in checks. The Starlette test client emitted one AnyIO deprecation warning. We extracted the nine-model inference release, checked its file hashes, replayed every ID and string in 108 continuations and rescored the new test with an independent batch size. Maximum absolute loss error was 1.73 × 10⁻⁸ nats per target. See the [per-model log](../reports/raw/sampling/verification.json).

## Rebuild the release

In a Git checkout, commit your intended release contents, then run `python scripts/package.py`. The script archives HEAD under a single `neurocore/` directory and embeds the same ZIP bytes in a standalone, script-free HTML page. It omits ignored datasets, caches, optimizer states and local environments. The page shows the archive digest. Test the extracted project using the [quick start](../README.md) and [contribution checks](../CONTRIBUTING.md).

The Docker build uses public PyPI, PyTorch and npm registries. On a managed network with an additional certificate authority, mount your trusted CA bundle as a BuildKit secret for dependency installation. This environment needed that adjustment for pip, uv and npm. No certificate or registry credential is distributed.
