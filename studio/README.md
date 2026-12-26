# NeuroCore Studio

The React and TypeScript client reads the local FastAPI catalog and requests real forward passes. No external font or chart services are needed. Node 22.12+ is recommended. Install Python dependencies with `uv sync --locked` at the repository root.

```bash
cd studio
npm ci
npm run build
cd ..
uv run --locked neurocore serve
```

Open http://127.0.0.1:8787/. Start the server **after** building so FastAPI mounts the compiled site. For development run `npm run dev` in this directory while FastAPI is running. Vite forwards API requests to port 8787.

## Interaction guide

- Choose a run in the top bar. Local runs override archived runs with the same name. “Recorded fixture” identifies bundled checkpoints and measurements from synthetic stories. The host hardware card describes the current API server.
- Select a checkpoint from Overview to generate a continuation. Inspect a sampled token to compare its raw model probability with its probability under the decoding settings. UTF-8 characters can span multiple tokens.
- Tokenizer Lab shows byte groups, IDs and a reconstruction as you type. Click a token or byte group to inspect it. A middle dot denotes a space. The reference tokenizer reports merges in learned rank order.
- In Model Laboratory, change the dimensions and validate to compute parameter storage. Open Architecture Explorer to inspect your validated draft. Storage counts shared weights only once. The overview illustration caps the drawn stack at six blocks and labels the actual count.
- Attention Explorer runs reference attention and includes BOS. Hover or focus a cell for its weight. Rows index queries and columns index keys. Attention alone cannot establish causal explanations.
- Training Monitor polls every five seconds while visible. Comparison synchronizes curves by optimizer step and lists the configuration differences. Missing metrics are left blank. Local training stays in the CLI.

## Real integration tests

After building, run `npx playwright install --with-deps chromium` once and `npm test` here. Tests use the bundled smoke run, require a second run, and start FastAPI automatically if needed. To target a running build, set `STUDIO_URL=http://127.0.0.1:8787`. To use system Chromium set `CHROMIUM_PATH=/usr/bin/chromium`. No remote dataset or language service is needed.

`npm run typecheck` checks the client, Vite configuration and browser tests. `npm run format` applies Prettier.
