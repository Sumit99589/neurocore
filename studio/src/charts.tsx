import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Panel, num } from "./shared";
import type { History, Metric } from "./api";
import { useMemo } from "react";

const palette = ["#00816b", "#d27b31", "#5556c1"];
type Series = [string, string][];
const axis = (v: number) =>
  Math.abs(v) >= 1000
    ? num(v / 1000, 1) + "k"
    : v === 0
      ? "0"
      : String(+v.toPrecision(3));
export function Curve({
  title,
  series,
  data,
  compact = false,
  syncId,
}: {
  title: string;
  series: Series;
  data: object[];
  compact?: boolean;
  syncId?: string;
}) {
  return (
    <Panel
      title={title}
      action={
        <div className="legend">
          {series.map(([key, name], i) => (
            <span key={key}>
              <b style={{ background: palette[i] }} />
              {name}
            </span>
          ))}
        </div>
      }
    >
      {data.length ? (
        <div
          className={"plot " + (compact ? "compact" : "")}
          aria-label={title + " by step"}
        >
          <ResponsiveContainer width="100%" height="100%" minWidth={0}>
            <LineChart
              data={data}
              syncId={syncId}
              syncMethod="value"
              margin={{ top: 6, left: 0, right: 14, bottom: 0 }}
            >
              <CartesianGrid
                stroke="#e4e9e9"
                vertical={false}
                strokeDasharray="4 3"
              />
              <XAxis
                dataKey="step"
                type="number"
                domain={["dataMin", "dataMax"]}
                tickLine={false}
                axisLine={false}
                minTickGap={22}
                tickMargin={9}
              />
              <YAxis
                tickFormatter={axis}
                domain={["auto", "auto"]}
                tickLine={false}
                axisLine={false}
                width="auto"
                tickMargin={9}
                tickCount={5}
              />
              <Tooltip
                labelFormatter={(v) => "Step " + v}
                formatter={(v) =>
                  typeof v === "number" ? String(+v.toPrecision(5)) : String(v)
                }
                isAnimationActive={false}
                contentStyle={{ borderRadius: 8, border: "1px solid #d4dddd" }}
              />
              {series.map(([key, label], i) => (
                <Line
                  key={key}
                  dataKey={key}
                  name={label}
                  stroke={palette[i]}
                  strokeWidth={2.2}
                  dot={
                    key === "val_loss" || data.length === 1
                      ? {
                          r: 3,
                          fill: palette[i],
                          stroke: "white",
                          strokeWidth: 1,
                        }
                      : false
                  }
                  connectNulls
                  isAnimationActive={false}
                  type="linear"
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <div className="empty">No observations yet</div>
      )}
      <div className="axis-caption">Optimizer step</div>
    </Panel>
  );
}
export function Loss({
  metrics,
  compact,
}: {
  metrics: Metric[];
  compact?: boolean;
}) {
  return (
    <Curve
      title="Cross-entropy loss"
      series={[
        ["train_loss", "Training"],
        ["val_loss", "Validation"],
      ]}
      data={metrics}
      compact={compact}
    />
  );
}

export function Comparison({
  left,
  right,
  names,
}: {
  left: History;
  right: History;
  names: string[];
}) {
  const merged = useMemo(() => {
    const rows = new Map<number, Record<string, number | undefined>>();
    for (const [i, history] of [left, right].entries()) {
      for (const m of history.metrics)
        rows.set(m.step, {
          ...rows.get(m.step),
          step: m.step,
          ["loss" + i]: m.val_loss,
          ["rate" + i]: m.tokens_per_sec,
          ["train" + i]: m.train_loss,
          ["norm" + i]: m.grad_norm,
        });
    }
    return [...rows.values()].sort((a, b) => a.step! - b.step!);
  }, [left, right]);
  return (
    <div className="twocol">
      {[
        ["loss", "Validation loss"],
        ["train", "Training loss"],
        ["rate", "Tokens per second"],
        ["norm", "Gradient norm"],
      ].map(([prefix, label]) => (
        <Curve
          key={prefix}
          title={label}
          syncId="compare"
          data={merged}
          series={names.map((n, i) => [prefix + i, n])}
        />
      ))}
    </div>
  );
}
