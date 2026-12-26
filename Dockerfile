FROM node:24-bookworm-slim AS web
WORKDIR /app/studio
COPY studio/package*.json ./
RUN npm ci
COPY studio/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
WORKDIR /app
RUN pip install --no-cache-dir uv==0.13.9 && useradd -m -u 10001 researcher
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY src/ src/
RUN uv sync --locked --no-dev --no-editable
COPY configs/ configs/
COPY examples/ examples/
COPY experiments/ experiments/
COPY reports/raw/ablation.json reports/raw/ablation.json
COPY --from=web /app/studio/dist/ studio/dist/
RUN chmod -R a+rX configs examples experiments reports studio/dist && \
    mkdir runs cache artifacts && chown researcher:researcher runs cache artifacts
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER researcher
EXPOSE 8787
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/api/health', timeout=3)"
CMD ["neurocore","serve","--host","0.0.0.0"]
