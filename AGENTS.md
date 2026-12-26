# Working on NeuroCore

Use Python 3.11–3.12, uv sync --locked and npm ci in studio. Run uv run pytest and uv run ruff check after each change. Keep offline tests network-free. Use only bounded CPU fixtures by default. Never commit caches, secrets or raw user data.

Dependencies flow from configuration to tokenizer/data and models, then training, generation, evaluation, experiments and API. Studio communicates via JSON and streamed NDJSON. Keep tensor operations explicit. No pretrained weights, external LLM APIs, transformer classes or external trainer. Evaluate next-token targets only. Keep test documents outside vocabulary learning and model selection. Never fabricate metrics. Keep logs for published numbers, report hardware and mark pending runs. Follow ROADMAP.md in order.
