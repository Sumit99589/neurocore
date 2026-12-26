import { useState } from "react";
import { ArrowDown, Calculator, CheckCircle2 } from "lucide-react";
import type { Inspection, Model, Overview } from "./api";
import { json } from "./api";
import { Panel, Stats, mib, num, Link, ErrorBox } from "./shared";

function ModelStats({ m }: { m: Inspection }) {
  return (
    <Stats
      items={[
        ["Unique parameters", num(m.parameters)],
        ["Trainable", num(m.trainable)],
        ["FP32 weights", mib(m.bytes)],
        ["16-bit weights", mib(m.bytes / 2)],
      ]}
    />
  );
}
function Distribution({ m }: { m: Inspection }) {
  return (
    <Panel title="Parameter distribution">
      <div className="bars">
        {Object.entries(m.groups).map(([name, count]) => (
          <div key={name}>
            <code>{name}</code>
            <div className="track">
              <div style={{ width: (100 * count) / m.parameters + "%" }} />
            </div>
            <span>{num(count)}</span>
          </div>
        ))}
      </div>
    </Panel>
  );
}
function Diagram({ c }: { c: Model }) {
  const width = c.dim / c.heads,
    norm = c.norm === "rms" ? "RMSNorm" : "LayerNorm";
  return (
    <Panel
      title="Decoder topology"
      action={<span className="muted">B × T × D</span>}
    >
      <div className="schematic">
        <span>Input IDs · B × T</span>
        <ArrowDown />
        <div className="module">
          Token embeddings{c.position === "learned" ? " + position" : ""}
          <small>B × T × {c.dim}</small>
        </div>
        <ArrowDown />
        <div className="block-wrap">
          <span>Decoder block × {c.layers}</span>
          <div className="residual">
            <span>{norm}</span>
            <div className="module focus">
              {c.kv_heads === c.heads
                ? "Multi-head attention"
                : "Grouped-query attention"}
              <small>
                {c.heads} Q · {c.kv_heads} K/V · {width} wide
              </small>
              <div className="heads">
                {Array.from({ length: Math.min(c.heads, 32) }, (_, i) => (
                  <i
                    key={i}
                    style={{
                      opacity:
                        Math.floor((i * c.kv_heads) / c.heads) % 2 ? 0.55 : 1,
                    }}
                  />
                ))}
              </div>
              <small>
                {c.position === "rope" ? "RoPE · " : ""}causal ·{" "}
                {c.backend.toUpperCase()}
              </small>
            </div>
          </div>
          <span>⊕ Residual</span>
          <div className="residual">
            <span>{norm}</span>
            <div className="module focus">
              {c.activation === "gelu" ? "GELU" : "SwiGLU"} feed-forward
              <small>
                {c.dim} → {c.hidden} → {c.dim}
              </small>
            </div>
          </div>
          <span>⊕ Residual</span>
        </div>
        <ArrowDown />
        <div className="module">
          {norm} → LM head {c.tie ? "(tied)" : ""}
          <small>B × T × {c.vocab_size}</small>
        </div>
      </div>
    </Panel>
  );
}
export function Architecture({
  models,
  selected,
  setModel,
}: {
  models: Record<string, Inspection>;
  selected: string;
  setModel: (name: string) => void;
}) {
  const m = models[selected];
  return (
    <>
      <div className="toolbar">
        <label>
          Configuration
          <select value={selected} onChange={(e) => setModel(e.target.value)}>
            {Object.keys(models).map((name) => (
              <option key={name}>{name}</option>
            ))}
          </select>
        </label>
        <Link to="laboratory">Edit configuration</Link>
      </div>
      <Panel>
        <ModelStats m={m} />
      </Panel>
      <div className="twocol">
        <Diagram c={m.config} />
        <div className="stack">
          <Distribution m={m} />
          <Panel
            title="Tensor shapes"
            action={
              <span className="count">{Object.keys(m.shapes).length}</span>
            }
          >
            <div className="scroll bounded">
              <table>
                <thead>
                  <tr>
                    <th>Parameter</th>
                    <th>Shape</th>
                    <th>Count</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(m.shapes).map(([k, v]) => (
                    <tr key={k}>
                      <td>
                        <code>{k}</code>
                      </td>
                      <td>{v.join(" × ")}</td>
                      <td>{num(v.reduce((a, b) => a * b))}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        </div>
      </div>
    </>
  );
}
const sizes: [keyof Model, string][] = [
  ["dim", "Model width"],
  ["hidden", "FFN width"],
  ["layers", "Layers"],
  ["heads", "Query heads"],
  ["kv_heads", "K/V heads"],
  ["context", "Context"],
  ["vocab_size", "Vocabulary"],
  ["dropout", "Dropout"],
  ["init_std", "Init σ"],
  ["eps", "Norm ε"],
  ["rope_base", "RoPE base"],
];
const enums: [keyof Model, string, string[]][] = [
  ["position", "Positions", ["learned", "rope"]],
  ["norm", "Normalization", ["layer", "rms"]],
  ["activation", "Activation", ["gelu", "swiglu"]],
  ["backend", "Attention", ["reference", "sdpa"]],
];
export function Laboratory({
  overview,
  initial,
  publish,
}: {
  overview: Overview;
  initial: Inspection;
  publish: (value: Inspection) => void;
}) {
  const [draft, setDraft] = useState<Record<string, number | string | boolean>>(
    initial.config,
  );
  const [m, set] = useState<Inspection | undefined>(initial);
  const [error, fail] = useState("");
  const [busy, wait] = useState(false);
  function change(key: string, value: string | boolean) {
    setDraft({ ...draft, [key]: value });
    set(undefined);
    fail("");
  }
  async function inspect() {
    wait(true);
    try {
      const body = { ...draft };
      for (const [key] of sizes) body[key] = Number(body[key]);
      const result = await json<Inspection>("inspect", body);
      set(result);
      publish(result);
    } catch (e) {
      fail((e as Error).message);
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <div className="preset-row">
        {Object.entries(overview.presets).map(([name, p]) => (
          <button
            key={name}
            disabled={busy}
            onClick={() => {
              setDraft(p.config);
              set(p);
              publish(p);
              fail("");
            }}
          >
            <strong>{name}</strong>
            <span>{num(p.parameters)} params</span>
          </button>
        ))}
      </div>
      <div className="twocol">
        <Panel title="Model configuration">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              inspect();
            }}
          >
            <fieldset disabled={busy} className="grid grid-cols-2 gap-4">
              {sizes.map(([k, label]) => (
                <label key={k}>
                  {label}
                  <input
                    type="number"
                    step="any"
                    required
                    value={String(draft[k])}
                    onChange={(e) => change(k, e.target.value)}
                  />
                </label>
              ))}
              {enums.map(([k, label, opts]) => (
                <label key={k}>
                  {label}
                  <select
                    value={String(draft[k])}
                    onChange={(e) => change(k, e.target.value)}
                  >
                    {opts.map((o) => (
                      <option key={o}>{o}</option>
                    ))}
                  </select>
                </label>
              ))}
              <label className="inline">
                <input
                  type="checkbox"
                  checked={Boolean(draft.tie)}
                  onChange={(e) => change("tie", e.target.checked)}
                />
                Tie weights
              </label>
            </fieldset>
            <ErrorBox error={error} />
            <button type="submit" disabled={busy} className="primary">
              <Calculator size={16} />
              Validate and inspect
            </button>
          </form>
        </Panel>
        <div className="stack">
          {m ? (
            <>
              <Panel
                title="Valid configuration"
                action={<CheckCircle2 size={19} color="#007762" />}
              >
                <ModelStats m={m} />
                <div className="panel-foot">
                  <Link to="architecture">Explore architecture</Link>
                </div>
              </Panel>
              <Distribution m={m} />
            </>
          ) : (
            <Panel>
              <p className="pad">
                Validate this configuration to see its parameter counts and
                memory requirements.
              </p>
            </Panel>
          )}
          <p className="muted">
            Weight storage excludes optimizer state, activations, gradients and
            runtime overhead. Edits remain in this session.
          </p>
        </div>
      </div>
    </>
  );
}
