import {
  ArrowUpRight,
  Box,
  Cpu,
  Database,
  FileBox,
  HeartPulse,
  Layers3,
  Monitor,
} from "lucide-react";
import type { History, Inspection, Overview as Data, Run } from "./api";
import { Panel, Link, Stats, mib, num, source } from "./shared";
import { Loss } from "./charts";

// Axonometric schematic. The stack is capped for readability, labels are exact.
function Stack({ layers }: { layers: number }) {
  const n = Math.min(layers, 6),
    z = 119 / (n + 1);
  return (
    <svg
      role="img"
      aria-label={layers + "-layer decoder schematic"}
      viewBox="0 0 365 193"
    >
      <g fill="none" stroke="#abcfc3" strokeWidth=".8" strokeDasharray="3 3">
        <path d="M26 93l167 93 163-90M14 84l166-78 171 79M92 55v87m180-87v87" />
      </g>
      <g transform="translate(184 146) scale(1 .48)" strokeLinejoin="round">
        {Array.from({ length: n + 2 }, (_, i) => {
          const end = i === n + 1,
            accent = i !== 0 && !end;
          return (
            <g
              key={i}
              transform={"translate(0 " + -i * z * 1.85 + ") scale(1 .74)"}
              stroke={accent ? "#08775d" : "#579888"}
              strokeWidth={1.35}
            >
              <path
                d="M-94 0v18L0 112l94-94V0"
                fill={accent ? "#08866b" : "#bbded2"}
              />
              <path
                d="M0 94v18l94-94V0"
                fill={accent ? "#065846" : "#8ac8b4"}
              />
              <path
                d="M-94 0L0 -94L94 0L0 94Z"
                fill={accent ? "#78dabc" : "#e4fbf1"}
              />
              <g
                transform="rotate(45)"
                stroke={accent ? "#1d9f81" : "#4ca891"}
                strokeWidth=".85"
                opacity=".85"
              >
                {Array.from({ length: 11 }, (_, k) => (
                  <path
                    key={k}
                    d={
                      "M" +
                      (k * 11 - 55) +
                      " -66v132M-66 " +
                      (k * 11 - 55) +
                      "h132"
                    }
                  />
                ))}
              </g>
              {end && (
                <g transform="rotate(45)" fill="#177b64" stroke="none">
                  {[-44, -22, 0, 22, 44].map((x) =>
                    [-44, -22, 0, 22, 44].map((y) => (
                      <circle key={x + "," + y} cx={x} cy={y} r="3.5" />
                    )),
                  )}
                </g>
              )}
            </g>
          );
        })}
      </g>
      <g stroke="#6ba896" fill="none">
        <path d="M237 41l24-16h79M122 91H18m218 53 44 18h76" />
      </g>
      <g fill="#296757" fontFamily="var(--font-mono)" fontSize="10.5">
        <text x="265" y="19">
          LM head
        </text>
        <text x="18" y="84">
          Blocks × {layers}
        </text>
        <text x="286" y="156">
          Embeddings
        </text>
      </g>
    </svg>
  );
}
function Hardware({ hardware: h }: { hardware: Data["hardware"] }) {
  return (
    <Panel title="Host hardware" action={<Cpu size={17} />}>
      <div className="hardware">
        <div>
          <Monitor size={16} />
          <span>{h.cpu}</span>
        </div>
        <dl>
          {[
            ["Device", h.device.toUpperCase()],
            ["Threads", h.threads],
            ["RAM", num(h.ram_gb, 1) + " GiB"],
            ["PyTorch", h.torch],
          ].map(([k, v]) => (
            <div key={k}>
              <dt>{k}</dt>
              <dd>{v}</dd>
            </div>
          ))}
        </dl>
      </div>
    </Panel>
  );
}
function Card({ inspection: m, run }: { inspection: Inspection; run?: Run }) {
  const c = m.config;
  return (
    <section className="panel hero">
      <div className="hero-copy">
        <div className="eyebrow">
          <Box size={15} />
          Decoder-only transformer
        </div>
        <div className="title-row">
          <h2>{run?.name || "Smoke preset"}</h2>
          {run && <span className="status">{run.status}</span>}
        </div>
        <p>
          {c.layers} layers <b>·</b> {c.heads} attention heads <b>·</b> {c.dim}{" "}
          model width <b>·</b> {c.context} context
        </p>
        <Link to="architecture">Explore architecture</Link>
      </div>
      <div className="graphic">
        <Stack layers={c.layers} />
      </div>
      <Stats
        items={[
          ["Parameters", num(m.parameters)],
          ["FP32 weights", mib(m.bytes)],
          ["Tokens processed", num(run?.latest?.tokens)],
          [
            "Training step",
            run?.latest
              ? num(run.latest.step) + " / " + num(run.config.train.steps)
              : "—",
          ],
        ]}
      />
    </section>
  );
}
export function Overview({
  overview,
  run,
  history,
  choose,
}: {
  overview: Data;
  run?: Run;
  history?: History;
  choose: (name: string) => void;
}) {
  return (
    <>
      <Card inspection={run?.inspection ?? overview.presets.smoke} run={run} />
      {run && (
        <div className="split">
          <Loss metrics={history?.metrics ?? []} compact />
          <Panel
            title="Checkpoints"
            action={
              <span className="count">
                {run.checkpoints.filter((c) => c !== "best").length}
              </span>
            }
          >
            <div className="checkpoint-list">
              {run.checkpoints.map((c) => (
                <a key={c} href={"#generation/" + encodeURIComponent(c)}>
                  <FileBox size={17} />
                  <span>{c}</span>
                  {c === "best" && run.best && (
                    <small>→ {run.best.checkpoint}</small>
                  )}
                  <ArrowUpRight size={14} />
                </a>
              ))}
              {run.checkpoints.length === 0 && <p>No checkpoints saved</p>}
            </div>
            {run.best && (
              <p className="muted px-5 pb-4">
                Best validation loss <strong>{num(run.best.loss, 4)}</strong>
              </p>
            )}
            <div className="panel-foot">
              <Link to="training">Open training monitor</Link>
            </div>
          </Panel>
        </div>
      )}
      <div className="split">
        <Panel
          title="Recent experiments"
          action={<Link to="experiments">Compare</Link>}
        >
          {overview.runs.length ? (
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>Source</th>
                    <th>Step</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {overview.runs.slice(0, 6).map((r) => (
                    <tr key={r.name}>
                      <td>
                        <button
                          onClick={() => {
                            choose(r.name);
                            location.hash = "training";
                          }}
                          className="link"
                        >
                          <Layers3 size={15} />
                          {r.name}
                        </button>
                      </td>
                      <td>{source(r)}</td>
                      <td>{num(r.latest?.step)}</td>
                      <td>
                        <span className="status">{r.status}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="empty">
              <Database />
              Start your first run with{" "}
              <code>neurocore train --config configs/smoke.yaml</code>
            </div>
          )}
        </Panel>
        <Hardware hardware={overview.hardware} />
      </div>
      <p className="flex gap-2 items-start muted">
        <HeartPulse size={16} />
        Hardware describes this server. Recorded fixtures use saved measurements
        from synthetic training data.
      </p>
    </>
  );
}
