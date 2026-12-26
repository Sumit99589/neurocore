import { useEffect, useState } from "react";
import { json } from "./api";
import type { Attention as Result, Run } from "./api";
import { Panel, Checkpoint, num, visible, ErrorBox } from "./shared";

function Heatmap({ data }: { data: Result }) {
  const [point, select] = useState([0, 0]);
  const [q, k] = point;
  const n = data.tokens.length;
  const side = n <= 10 ? 52 : n <= 18 ? 36 : 24;
  const label = (i: number) => i + " · " + visible(data.tokens[i]);
  return (
    <Panel
      title="Attention weights"
      action={
        <span className="muted">
          {n} × {n} · Reference backend
        </span>
      }
    >
      <div className="matrix-summary">
        <span>
          Query <code>{label(q)}</code> → Key <code>{label(k)}</code>
        </span>
        <strong>{num(100 * data.matrix[q][k], 3)}%</strong>
      </div>
      <div className="scroll">
        <div
          className="matrix"
          style={{
            gridTemplateColumns: "104px repeat(" + n + ", " + side + "px)",
          }}
        >
          <span className="muted">Q ↓ &nbsp; K →</span>
          {data.tokens.map((t, i) => (
            <span className="top-label" title={label(i)} key={i}>
              {i} {visible(t)}
            </span>
          ))}
          {data.matrix.map((row, i) => (
            <div className="contents" key={i}>
              <span className="row-label" title={label(i)}>
                {label(i)}
              </span>
              {row.map((v, j) => (
                <button
                  key={j}
                  type="button"
                  title={label(i) + " → " + label(j) + " = " + v.toFixed(5)}
                  style={{
                    height: side,
                    backgroundColor:
                      j > i
                        ? "#f4f6f6"
                        : "rgba(0,114,90," + (0.055 + 0.945 * v) + ")",
                    color: v > 0.55 ? "white" : "#183932",
                  }}
                  aria-pressed={i === q && j === k}
                  onClick={() => select([i, j])}
                  onFocus={() => select([i, j])}
                  onMouseEnter={() => select([i, j])}
                >
                  {n <= 10 && j <= i ? v.toFixed(2) : ""}
                </button>
              ))}
            </div>
          ))}
        </div>
      </div>
      <div className="color-key">
        0 <span /> 1 <i /> Future positions masked
      </div>
    </Panel>
  );
}

export function Attention({ run }: { run: Run }) {
  const [checkpoint, choose] = useState(run.checkpoints[0]);
  const [prompt, setPrompt] = useState(
    "Once upon a time, Mia found a little boat.",
  );
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(0);
  const [result, set] = useState<Result>();
  const [error, fail] = useState("");
  const [busy, wait] = useState(false);
  const c = run.config.model;
  useEffect(() => {
    const controller = new AbortController();
    wait(true);
    fail("");
    const timer = setTimeout(async () => {
      try {
        const data = await json<Result>(
          "attention",
          { run: run.name, checkpoint, prompt, layer, head },
          controller.signal,
        );
        if (!controller.signal.aborted) set(data);
      } catch (e) {
        if (!controller.signal.aborted) {
          set(undefined);
          fail((e as Error).message);
        }
      } finally {
        if (!controller.signal.aborted) wait(false);
      }
    }, 230);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [run.name, checkpoint, prompt, layer, head]);
  return (
    <>
      <Panel>
        <div className="pad grid md:grid-cols-3 gap-4">
          <Checkpoint run={run} value={checkpoint} onChange={choose} />
          <label>
            Layer
            <select value={layer} onChange={(e) => setLayer(+e.target.value)}>
              {Array.from({ length: c.layers }, (_, i) => (
                <option key={i}>{i}</option>
              ))}
            </select>
          </label>
          <label>
            Head
            <select value={head} onChange={(e) => setHead(+e.target.value)}>
              {Array.from({ length: c.heads }, (_, i) => (
                <option key={i}>{i}</option>
              ))}
            </select>
          </label>
          <label className="md:col-span-3">
            Prompt · up to {Math.min(128, c.context)} tokens including BOS
            <textarea
              rows={2}
              maxLength={512}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
            />
          </label>
        </div>
      </Panel>
      <ErrorBox error={error} />
      {busy ? (
        <div className="muted">Computing attention…</div>
      ) : (
        result && (
          <Heatmap
            key={[layer, head, prompt, checkpoint].join("/")}
            data={result}
          />
        )
      )}
      <p className="muted">
        Each row sums to one. Attention weights show how a query mixes values.
        They do not establish which tokens caused a prediction.
      </p>
    </>
  );
}
