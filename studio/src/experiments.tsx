import { useState } from "react";
import type { History, Run, Overview } from "./api";
import { useGet } from "./api";
import { Comparison, Curve, Loss } from "./charts";
import { Panel, Stats, num, source, Busy, Empty, ErrorBox } from "./shared";

export function Monitor({ run, history }: { run: Run; history?: History }) {
  if (!history) return <Busy />;
  const { metrics, samples } = history;
  const m = metrics.at(-1);
  const lastVal = [...metrics].reverse().find((x) => x.val_loss != null);
  return (
    <>
      <Panel
        title={"Step " + num(m?.step) + " of " + num(run.config.train.steps)}
        action={<span className="status">{run.status}</span>}
      >
        <div className="track mx-5 mb-4">
          <div
            style={{
              width: ((m?.step ?? 0) * 100) / run.config.train.steps + "%",
            }}
          />
        </div>
        <Stats
          items={[
            ["Training loss", num(m?.train_loss, 4)],
            ["Latest validation loss", num(lastVal?.val_loss, 4)],
            ["Validation PPL", num(lastVal?.perplexity, 3)],
            ["Processed tokens", num(m?.tokens)],
          ]}
        />
      </Panel>
      <div className="twocol">
        <Loss metrics={metrics} />
        <Curve
          title="Throughput"
          series={[["tokens_per_sec", "Tokens/s"]]}
          data={metrics}
        />
        <Curve title="Learning rate" series={[["lr", "LR"]]} data={metrics} />
        <Curve
          title="Gradient norm"
          series={[["grad_norm", "L2"]]}
          data={metrics}
        />
        <Curve
          title="Memory"
          series={
            metrics.some((m) => m.gpu_allocated_mb != null)
              ? [
                  ["cpu_mb", "CPU MiB"],
                  ["gpu_allocated_mb", "GPU used"],
                  ["gpu_reserved_mb", "GPU reserved"],
                ]
              : [["cpu_mb", "CPU MiB"]]
          }
          data={metrics}
        />
        <Curve
          title="Step duration"
          series={[["step_seconds", "Seconds"]]}
          data={metrics}
        />
      </div>
      <Panel>
        <Stats
          items={[
            ["Batch size", run.config.train.batch_size],
            ["Precision", run.config.train.precision.toUpperCase()],
            ["Seed", run.config.seed],
            ["Est. FLOPs", m?.flops.toExponential(2) ?? "—"],
          ]}
        />
      </Panel>
      {samples.length > 0 && (
        <Panel title="Training samples">
          {samples.map((s) => (
            <div className="sample" key={s.step}>
              <code>Step {s.step}</code>
              <p>{s.text}</p>
            </div>
          ))}
        </Panel>
      )}
      <details className="panel pad">
        <summary>Run configuration and dataset manifest</summary>
        <pre>
          {JSON.stringify(
            { config: run.config, dataset: history.dataset },
            null,
            2,
          )}
        </pre>
      </details>
    </>
  );
}

function fields(r: Run): Record<string, unknown> {
  const { model, train, data, seed } = r.config;
  return Object.assign(
    { seed, parameters: r.inspection.parameters },
    ...Object.entries({ model, train, data }).map(([group, items]) =>
      Object.fromEntries(
        Object.entries(items).map(([k, v]) => [group + "." + k, v]),
      ),
    ),
  );
}
function Diff({ left, right }: { left: Run; right: Run }) {
  const a = fields(left),
    b = fields(right);
  const keys = Object.keys(a).filter((k) => a[k] !== b[k]);
  return (
    <Panel
      title="Configuration differences"
      action={<span className="count">{keys.length}</span>}
    >
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Setting</th>
              <th>{left.name}</th>
              <th>{right.name}</th>
            </tr>
          </thead>
          <tbody>
            {keys.map((k) => (
              <tr key={k}>
                <td>
                  <code>{k}</code>
                </td>
                <td>{String(a[k])}</td>
                <td>{String(b[k])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}
export function Experiments({
  overview,
  left,
  history,
  epoch,
}: {
  overview: Overview;
  left?: Run;
  history?: History;
  epoch: number;
}) {
  const options = overview.runs.filter((r) => r.name !== left?.name);
  const [name, choose] = useState("");
  const right =
    options.find((r) => r.name === name) ??
    options.find((r) => r.name === "abl-rope-42") ??
    options[0];
  const other = useGet<History>(
    right ? "runs/" + right.name : undefined,
    epoch,
  );
  return (
    <>
      {left && right ? (
        <>
          <div className="toolbar">
            <span>
              Comparing <strong>{left.name}</strong> with
            </span>
            <select
              aria-label="Comparison run"
              value={right.name}
              onChange={(e) => choose(e.target.value)}
            >
              {options.map((r) => (
                <option key={r.name} value={r.name}>
                  {r.name} · {source(r)}
                </option>
              ))}
            </select>
          </div>
          <ErrorBox error={other.error} />
          {history && other.data ? (
            <Comparison
              left={history}
              right={other.data}
              names={[left.name, right.name]}
            />
          ) : (
            !other.error && <Busy />
          )}
          <Diff left={left} right={right} />
        </>
      ) : (
        <Empty>Two runs are required for synchronized charts.</Empty>
      )}
      <Panel
        title="Ablation results"
        action={
          <span className="muted">
            {overview.archived_ablations ? "Recorded CPU study" : "Local study"}
          </span>
        }
      >
        {overview.ablations.length ? (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Case</th>
                  <th>Seed</th>
                  <th>Parameters</th>
                  <th>Train tokens</th>
                  <th>Val. loss</th>
                  <th>Bits/byte</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {overview.ablations.map((a, i) => (
                  <tr key={i}>
                    <td>{a.case}</td>
                    <td>{a.seed}</td>
                    <td>{num(a.parameters)}</td>
                    <td>{num(a.train_tokens)}</td>
                    <td>{num(a.loss, 4)}</td>
                    <td>{num(a.bits_per_byte, 4)}</td>
                    <td>{a.status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="pad">No study available.</p>
        )}
      </Panel>
      <p className="muted">
        The charts share an optimizer step axis. Check batch size and context
        for token budget differences. Compare bits per byte across vocabularies.
      </p>
    </>
  );
}
