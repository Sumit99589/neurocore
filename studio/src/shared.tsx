import { ArrowRight, CircleAlert } from "lucide-react";
import type { ReactNode } from "react";
import type { Run } from "./api";

export const num = (v?: number | null, dp = 0) =>
  v == null
    ? "—"
    : v.toLocaleString("en-US", {
        minimumFractionDigits: dp,
        maximumFractionDigits: dp,
      });
export const mib = (n: number) => num(n / 1048576, 2) + " MiB";
export const source = (r: Run) =>
  r.archived
    ? "Recorded fixture"
    : r.config.data.source === "fixture"
      ? "Synthetic fixture"
      : r.config.data.source === "tinystories"
        ? "TinyStories"
        : r.config.data.source;
export const visible = (piece: string) =>
  piece.replaceAll(" ", "·").replaceAll("\n", "↵").replaceAll("\t", "⇥");
export function Panel({
  title,
  action,
  children,
  className = "",
}: {
  title?: string;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={"panel " + className}>
      {title && (
        <header>
          <h2>{title}</h2>
          {action}
        </header>
      )}
      {children}
    </section>
  );
}
export function Stats({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="stats">
      {items.map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}
export function ErrorBox({ error }: { error?: string }) {
  return error ? (
    <div className="error" role="alert">
      <CircleAlert size={16} />
      {error}
    </div>
  ) : null;
}
export function Link({ to, children }: { to: string; children: ReactNode }) {
  return (
    <a className="link" href={"#" + to}>
      {children}
      <ArrowRight size={14} />
    </a>
  );
}
export function Checkpoint({
  run,
  value,
  onChange,
}: {
  run: Run;
  value: string;
  onChange: (value: string) => void;
}) {
  return (
    <label>
      Checkpoint
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {run.checkpoints.map((c) => (
          <option key={c}>{c}</option>
        ))}
      </select>
    </label>
  );
}
export function Busy() {
  return (
    <div className="empty" role="status">
      Loading…
    </div>
  );
}
export function Empty({ children }: { children: ReactNode }) {
  return (
    <Panel>
      <div className="empty">{children}</div>
    </Panel>
  );
}
