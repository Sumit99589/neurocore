import { useState, useEffect } from "react";

export type Model = {
  dim: number;
  layers: number;
  heads: number;
  kv_heads: number;
  context: number;
  hidden: number;
  vocab_size: number;
  init_std: number;
  dropout: number;
  eps: number;
  rope_base: number;
  position: "rope" | "learned";
  backend: "sdpa" | "reference";
  norm: "layer" | "rms";
  activation: "gelu" | "swiglu";
  tie: boolean;
};
export type Inspection = {
  config: Model;
  parameters: number;
  trainable: number;
  bytes: number;
  shapes: Record<string, number[]>;
  groups: Record<string, number>;
};
export type Metric = {
  step: number;
  train_loss?: number;
  val_loss?: number;
  perplexity?: number;
  lr?: number;
  grad_norm?: number;
  tokens: number;
  tokens_per_sec?: number;
  step_seconds?: number;
  cpu_mb: number;
  gpu_allocated_mb?: number;
  gpu_reserved_mb?: number;
  flops: number;
};
export type Run = {
  name: string;
  config: {
    model: Model;
    train: { steps: number; lr: number; batch_size: number; precision: string };
    data: { source: string };
    seed: number;
  };
  checkpoints: string[];
  status: string;
  latest: Metric | null;
  inspection: Inspection;
  archived: boolean;
  best?: { checkpoint: string; loss: number };
};
export type Overview = {
  hardware: {
    device: string;
    cpu: string;
    threads: number;
    ram_gb: number;
    torch: string;
  };
  presets: Record<string, Inspection>;
  runs: Run[];
  archived_ablations: boolean;
  ablations: {
    case: string;
    seed: number;
    run: string;
    status: string;
    parameters?: number;
    loss?: number;
    bits_per_byte?: number;
    train_tokens?: number;
  }[];
};
export type History = {
  metrics: Metric[];
  samples: { step: number; text: string }[];
  dataset: object;
};
export type Encoding = {
  text: string;
  ids: number[];
  bytes: number[];
  pieces: string[];
  piece_bytes: number[][];
  decoded: string;
  steps: { left: number; right: number; id: number; count: number }[];
  frequencies: Record<string, number>;
  vocab_size: number;
  compression: number;
  backend: string;
  vocabulary: Record<string, string>;
};
export type Attention = { tokens: string[]; matrix: number[][] };
export type Token = {
  text: string;
  id: number;
  probability: number;
  sampling_probability: number;
  top: { piece: string; probability: number }[];
};

export async function request(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
) {
  const response = await fetch("/api/" + path, {
    signal,
    ...(body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }),
  });
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail;
    throw new Error(
      Array.isArray(detail)
        ? detail.map((d) => d.msg).join(". ")
        : detail || "API error " + response.status,
    );
  }
  return response;
}

export async function json<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  return (await request(path, body, signal)).json();
}

// Retain previous data during polls, but never show another run's history.
export function useGet<T>(path: string | undefined, epoch: number) {
  const [state, set] = useState<{ key?: string; data?: T; error?: string }>({});
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    json<T>(path, undefined, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) set({ key: path, data });
      })
      .catch((e) => {
        if (!controller.signal.aborted)
          set((old) => ({
            key: path,
            data: old.key === path ? old.data : undefined,
            error: e.message,
          }));
      });
    return () => controller.abort();
  }, [path, epoch]);
  return state.key === path ? state : {};
}

export async function* generate(
  body: object,
  signal: AbortSignal,
): AsyncGenerator<Token> {
  const response = await request("generate", { ...body, stream: true }, signal);
  if (!response.body) throw new Error("Missing response body");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      pending += value ?? "";
      const lines = pending.split("\n");
      pending = done ? "" : lines.pop()!;
      for (const line of lines) {
        if (!line.trim()) continue;
        const token = JSON.parse(line);
        if (token.error) throw new Error(token.error);
        yield token;
      }
      if (done) break;
    }
  } finally {
    reader.releaseLock();
  }
}
