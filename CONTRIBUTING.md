# Contributing to NeuroCore

Read [AGENTS.md](AGENTS.md) and the [engineering decisions](docs/decisions.md). Keep changes independently reviewable. Describe what changed, the mathematical or engineering rationale and any impact on saved weights or measurements.

```sh
uv sync --locked --extra hf
source .venv/bin/activate
ruff check
ruff format --check
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 pytest -q
cd studio
npm ci
npm run build
npx playwright install chromium
npm test
```

Set `CHROMIUM_PATH` to an existing Chromium executable to skip the browser download. CI verifies Python 3.11 and 3.12 on Linux and runs the frontend against the real API. Tests exercise local synthetic data. CUDA tests skip without a GPU. The [dataset guide](docs/data.md) explains the two opt-in network tests.

For new transformer components, use deterministic small-tensor tests covering gradients, masking and shape edge cases. For optimization changes compare numerical outputs against the reference and measure warm latency on matched inputs. For data changes report split and preprocessing impact, bump the cache schema for incompatible formats and check that tokenizer fitting cannot see evaluation text.

Regenerate `uv.lock` with `uv lock` when Python dependencies change. Commit the updated npm lockfile alongside frontend dependency changes. Keep trained snapshots, private corpora, machine-specific paths, credentials and tracker logs out of changes. The three small published examples are intentional exceptions for reproducibility. Preserve attribution and third-party licenses.

Research contributions should include the exact configuration, software revision, hardware, seeds, budget, validation methodology, raw evidence and failures. Do not tune against test data. Identify pending work plainly. Report suspected security issues privately to the repository maintainer.
