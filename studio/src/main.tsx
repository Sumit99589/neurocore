import { useState, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  LayoutGrid,
  ChartNoAxesCombined,
  GitCompareArrows,
  ScanText,
  Workflow,
  Grid2x2,
  TextCursorInput,
  FlaskConical,
  ArrowUpRight,
  BookOpen,
  ChevronRight,
  PanelLeft,
  RefreshCw,
  Box,
  Server,
  X,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { useGet } from "./api";
import type { History, Overview as Data, Inspection } from "./api";
import { Busy, ErrorBox, Empty, source } from "./shared";
import { Overview } from "./overview";
import { Tokenizer } from "./tokenizer";
import { Architecture, Laboratory } from "./model";
import { Monitor, Experiments } from "./experiments";
import { Attention } from "./attention";
import { Generation } from "./generation";
import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import "./style.css";

const pages: [string, string, LucideIcon, string][] = [
  ["overview", "Overview", LayoutGrid, "Workspace"],
  ["training", "Training Monitor", ChartNoAxesCombined, "Workspace"],
  ["experiments", "Experiment Comparison", GitCompareArrows, "Workspace"],
  ["tokenizer", "Tokenizer Lab", ScanText, "Inspect"],
  ["architecture", "Architecture Explorer", Workflow, "Inspect"],
  ["attention", "Attention Explorer", Grid2x2, "Inspect"],
  ["generation", "Generation Playground", TextCursorInput, "Build"],
  ["laboratory", "Model Laboratory", FlaskConical, "Build"],
];
function App() {
  const [route, go] = useState(location.hash);
  const [page, checkpoint] = route.slice(1).split("/");
  const [id, title, , section] = pages.find((p) => p[0] === page) ?? pages[0];
  const [epoch, tick] = useState(0);
  const [spin, refresh] = useState(false);
  const [open, toggle] = useState(false);
  const [name, choose] = useState("");
  const [model, setModel] = useState("");
  const [custom, store] = useState<Inspection>();
  const { data, error } = useGet<Data>("overview", epoch);
  const run =
    data?.runs.find((r) => r.name === name) ??
    data?.runs.find((r) => r.name === "smoke") ??
    data?.runs[0];
  const history = useGet<History>(
    run && ["overview", "training", "experiments"].includes(id)
      ? "runs/" + run.name
      : undefined,
    epoch,
  );
  const models: Record<string, Inspection> = { ...data?.presets };
  if (run) models["Run · " + run.name] = run.inspection;
  if (custom) models["Custom"] = custom;
  const key = Object.hasOwn(models, model)
    ? model
    : run
      ? "Run · " + run.name
      : "smoke";
  function select(name: string) {
    choose(name);
    setModel("");
  }
  useEffect(() => {
    function navigate() {
      go(location.hash);
      window.scrollTo(0, 0);
      toggle(false);
    }
    function close(e: KeyboardEvent) {
      if (e.key === "Escape") toggle(false);
    }
    const timer = setInterval(() => {
      if (!document.hidden) tick((x) => x + 1);
    }, 5000);
    window.addEventListener("hashchange", navigate);
    window.addEventListener("keydown", close);
    return () => {
      clearInterval(timer);
      window.removeEventListener("hashchange", navigate);
      window.removeEventListener("keydown", close);
    };
  }, []);
  useEffect(() => {
    document.title = title + " · NeuroCore Studio";
  }, [title]);
  function render() {
    if (!data) return error ? null : <Busy />;
    switch (id) {
      case "overview":
        return (
          <Overview
            overview={data}
            history={history.data}
            run={run}
            choose={select}
          />
        );
      case "tokenizer":
        return <Tokenizer run={run} />;
      case "architecture":
        return (
          <Architecture models={models} selected={key} setModel={setModel} />
        );
      case "laboratory":
        return (
          <Laboratory
            initial={models[key]}
            overview={data}
            publish={(m) => {
              store(m);
              setModel("Custom");
            }}
          />
        );
      case "experiments":
        return (
          <Experiments
            overview={data}
            epoch={epoch}
            left={run}
            history={history.data}
          />
        );
    }
    if (!run) return <Empty>Train a model to access this tool.</Empty>;
    if (id === "training") return <Monitor run={run} history={history.data} />;
    if (!run.checkpoints.length)
      return <Empty>Waiting for a saved checkpoint.</Empty>;
    if (id === "attention") return <Attention run={run} />;
    return <Generation run={run} initial={checkpoint} />;
  }
  return (
    <>
      {open && (
        <button
          aria-label="Dismiss navigation"
          className="overlay"
          onClick={() => toggle(false)}
        />
      )}
      <aside className={open ? "open" : ""}>
        <a href="#overview" className="brand">
          <img src="/mark.svg" alt="" />
          NeuroCore <span>Studio</span>
        </a>
        <button
          className="mobile close"
          aria-label="Close navigation"
          onClick={() => toggle(false)}
        >
          <X size={18} />
        </button>
        <nav>
          {["Workspace", "Inspect", "Build"].map((group) => (
            <div key={group}>
              <h3>{group}</h3>
              {pages
                .filter((p) => p[3] === group)
                .map(([slug, text, Icon]) => (
                  <a
                    key={slug}
                    href={"#" + slug}
                    onClick={() => toggle(false)}
                    aria-current={slug === id ? "page" : undefined}
                  >
                    <Icon size={17} />
                    {text}
                  </a>
                ))}
            </div>
          ))}
        </nav>
        <div className="bottom">
          <a href="/docs" target="_blank" rel="noreferrer">
            <BookOpen size={16} />
            API reference
            <ArrowUpRight className="ml-auto" size={14} />
          </a>
          <div className="server">
            <Server size={17} />
            <div>
              <b>Local API</b>
              <p>
                {error
                  ? "Unavailable"
                  : !data
                    ? "Connecting"
                    : data.hardware.device.toUpperCase() +
                      " · PyTorch " +
                      data.hardware.torch}
              </p>
            </div>
            <i className={!error && data ? "online" : ""} />
          </div>
        </div>
      </aside>
      <main>
        <div className="topbar">
          <button
            className="mobile"
            aria-label="Open navigation"
            onClick={() => toggle(true)}
          >
            <PanelLeft size={19} />
          </button>
          <div className="crumb">
            {section}
            <ChevronRight size={14} />
            <strong>{title}</strong>
          </div>
          <div className="flex items-center gap-2 ml-auto min-w-0">
            {run && (
              <label className="picker">
                <Box size={16} />
                Run
                <select
                  aria-label="Active run"
                  value={run.name}
                  onChange={(e) => select(e.target.value)}
                >
                  {data?.runs.map((r) => (
                    <option key={r.name}>{r.name}</option>
                  ))}
                </select>
              </label>
            )}
            <button
              aria-label="Refresh data"
              title="Refresh data"
              className="icon"
              onClick={() => {
                tick((x) => x + 1);
                refresh(true);
                setTimeout(() => refresh(false), 550);
              }}
            >
              <RefreshCw className={spin ? "animate-spin" : ""} size={15} />
            </button>
          </div>
        </div>
        <article>
          <div className="page-title">
            <h1>{title}</h1>
            {run && (
              <div className="provenance">
                {source(run)}
                <span />
                Seed {run.config.seed}
              </div>
            )}
          </div>
          <ErrorBox error={error ?? history.error} />
          <div className="contents" key={route + run?.name}>
            {render()}
          </div>
        </article>
      </main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
