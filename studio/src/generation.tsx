import { useEffect, useRef, useState } from "react";
import { Play, Square } from "lucide-react";
import type { Run, Token } from "./api";
import { generate } from "./api";
import { Panel, Checkpoint, num, visible, ErrorBox } from "./shared";

const defaults = {
  temperature: 0.8,
  top_p: 0.95,
  top_k: 20,
  repetition_penalty: 1,
  max_new_tokens: 48,
  seed: 42,
};
const controls: [keyof typeof defaults, string, number, number, number][] = [
  ["temperature", "Temperature", 0, 3, 0.01],
  ["top_p", "Top-p", 0.01, 1, 0.01],
  ["top_k", "Top-k", 0, 65536, 1],
  ["repetition_penalty", "Repetition penalty", 1, 3, 0.01],
  ["max_new_tokens", "New tokens", 1, 128, 1],
  ["seed", "Seed", 0, 4294967295, 1],
];

export function Generation({ run, initial }: { run: Run; initial: string }) {
  const [checkpoint, choose] = useState(
    run.checkpoints.includes(initial) ? initial : run.checkpoints[0],
  );
  const [prompt, setPrompt] = useState("Once upon a time");
  const [settings, setSettings] = useState(defaults);
  const [tokens, append] = useState<Token[]>([]);
  const [index, select] = useState(0);
  const [error, fail] = useState("");
  const [busy, wait] = useState(false);
  const [last, setLast] = useState<{ prompt: string; checkpoint: string }>();
  const controller = useRef<AbortController | null>(null);
  const token = tokens[index];
  useEffect(() => () => controller.current?.abort(), []);
  async function runModel() {
    const abort = new AbortController();
    controller.current = abort;
    append([]);
    select(0);
    fail("");
    wait(true);
    setLast({ prompt, checkpoint });
    try {
      for await (const t of generate(
        { run: run.name, prompt, checkpoint, ...settings },
        abort.signal,
      )) {
        if (!abort.signal.aborted) append((old) => [...old, t]);
      }
    } catch (e) {
      if (!abort.signal.aborted) fail((e as Error).message);
    } finally {
      wait(false);
    }
  }
  return (
    <div className="split">
      <div className="stack">
        <Panel title="Prompt">
          <form
            id="sampling"
            onSubmit={(e) => {
              e.preventDefault();
              runModel();
            }}
          >
            <textarea
              rows={3}
              aria-label="Prompt"
              maxLength={512}
              disabled={busy}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
            />
            <ErrorBox error={error} />
            {busy ? (
              <button
                className="secondary"
                type="button"
                onClick={() => controller.current?.abort()}
              >
                <Square size={14} />
                Stop
              </button>
            ) : (
              <button className="primary" type="submit">
                <Play size={14} />
                Generate
              </button>
            )}
          </form>
        </Panel>
        <Panel
          title="Completion"
          action={
            <span className="muted">
              {tokens.length} tokens {last && "· " + last.checkpoint}
            </span>
          }
        >
          {last ? (
            <div className="output">
              <span>{last.prompt}</span>
              {tokens.map((t) => t.text).join("")}
            </div>
          ) : (
            <p className="pad muted">
              Generate a continuation to inspect the sampled tokens.
            </p>
          )}
          {tokens.length > 0 && (
            <div className="tokens">
              {tokens.map((t, i) => (
                <button
                  key={i}
                  aria-pressed={i === index}
                  title={"ID " + t.id}
                  onClick={() => select(i)}
                  className="piece small"
                >
                  {visible(t.text) || (t.id === 2 ? "‹eos›" : "#" + t.id)}
                </button>
              ))}
            </div>
          )}
        </Panel>
        {token && (
          <Panel
            title={"Token " + (index + 1) + " · ID " + token.id}
            action={
              <span className="muted">
                Model {num(token.probability * 100, 2)}% · Sample{" "}
                {num(token.sampling_probability * 100, 2)}%
              </span>
            }
          >
            <p className="px-5 muted">
              Top candidates before sampling adjustments
            </p>
            <div className="bars">
              {token.top.map((t, i) => (
                <div key={i}>
                  <code>{visible(t.piece)}</code>
                  <div className="track">
                    <div style={{ width: t.probability * 100 + "%" }} />
                  </div>
                  <span>{num(t.probability * 100, 3)}%</span>
                </div>
              ))}
            </div>
          </Panel>
        )}
      </div>
      <Panel title="Sampling">
        <fieldset className="pad grid gap-4" disabled={busy}>
          <Checkpoint run={run} value={checkpoint} onChange={choose} />
          {controls.map(([key, label, min, max, step]) => (
            <label key={key}>
              {label}
              <input
                form="sampling"
                type="number"
                required
                min={min}
                max={max}
                step={step}
                value={Number.isNaN(settings[key]) ? "" : settings[key]}
                onChange={(e) =>
                  setSettings({ ...settings, [key]: e.target.valueAsNumber })
                }
              />
            </label>
          ))}
          <p className="muted">
            Temperature 0 selects greedy decoding. Top-k 0 and top-p 1 disable
            filtering. Sampling stops at EOS.
          </p>
        </fieldset>
      </Panel>
    </div>
  );
}
