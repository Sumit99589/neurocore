# Local HTTP API

From the repository root run `neurocore serve` after activating the Python environment. Interactive schemas are at [localhost:8787/docs](http://127.0.0.1:8787/docs). Build Studio first to mount the frontend at `/`. Use `--root other-runs`, `--port 8788` or `--device cuda` as needed. The API defaults to CPU, two PyTorch threads and loopback. It has no authentication. Keep the server on a trusted local network. Avoid publishing personal run directories, source paths, prompts or samples.

| HTTP | Endpoint | Payload or result |
| --- | --- | --- |
| GET | /api/health | Simple process readiness |
| GET | /api/overview | Host, four presets, local and recorded runs, checkpoint names, ablation rows |
| GET | /api/runs/{name} | Metric history, samples, hardware, dataset manifest |
| GET | /api/runs/{name}/status | Latest metrics, recorded status, best checkpoint, configuration |
| POST | /api/inspect | Model configuration → shapes, parameter groups, FP32 weight bytes |
| POST | /api/tokenize | `{"run":"smoke","text":"Once 🦊"}` → byte lists, merge steps, IDs, vocabulary, reconstruction |
| POST | /api/attention | `{"run":"smoke","prompt":"Once","layer":0,"head":0}` → tokens and attention matrix |
| POST | /api/generate | Completion and per-token records or streaming NDJSON |

```sh
curl -sS http://127.0.0.1:8787/api/overview
curl -N -H 'Content-Type: application/json' http://127.0.0.1:8787/api/generate \
  -d '{"run":"fixture-demo","checkpoint":"best","prompt":"Once upon a time","max_new_tokens":64,"temperature":0,"stream":true}'
```

Set `stream` to false for a single object with `text` and `tokens`. With streaming, parse one JSON object per line, appending the `text` delta. Every event includes the selected ID, raw probability, post-filter sampling probability and five highest raw alternatives. See [generation](generation.md). `checkpoint` defaults to `best`. `step-000100` selects a specific saved directory. Local run names shadow recorded examples of the same name. Move a local run outside the run root to see its archived counterpart again. The server uses `artifacts/ablation.json` if present and otherwise reads the recorded summary.

## Limits and failure handling

- Pydantic rejects unknown fields, nonfinite numbers and incompatible dimensions. An unknown run or missing checkpoint returns HTTP 404. Invalid fields and exceeded limits return HTTP 422. The JSON `detail` field is an error string or an array of validation errors. Corrupt local artifacts are operational errors and can produce HTTP 500. A stream already started can close early on an exception.
- Run names begin with an alphanumeric character and contain at most 64 letters, digits, dots, underscores or dashes. No request selects arbitrary file paths. Use only trusted local directories. No endpoint launches training or deserializes optimizer state.
- Model inspection supports up to 48 layers, width 4,096, inner width 16,384 and context 8,192. Inference allows up to 60M parameters, 64 heads and context 1,024. One model operation at a time loads weights on demand. There is no production job queue or multiuser isolation.
- Tokenization allows 2,048 characters. Omitting the run fits or loads the default synthetic fixture tokenizer. Prompts allow 512 characters. Attention requires at most 128 tokens including BOS and must fit the model context. Indices are zero-based. Capture materializes the requested layer with reference attention. Attention scores alone cannot establish a causal explanation.
- Generation truncates long prompts to the current context. Request 1–128 new tokens, temperature 0–3, top-k 0–65,536, top-p in (0, 1], repetition penalty 1–3, an unsigned 32-bit seed and up to 16 stop IDs. Basic KV caching defaults on.
