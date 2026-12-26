import { useEffect, useState } from "react";
import type { Encoding, Run } from "./api";
import { json } from "./api";
import { Panel, Stats, ErrorBox, visible, num } from "./shared";

export function Tokenizer({ run }: { run?: Run }) {
  const [text, setText] = useState(
    "Once upon a time, Mia found a little blue boat. ⛵",
  );
  const [data, setData] = useState<Encoding>();
  const [error, fail] = useState("");
  const [index, pick] = useState(0);
  const name = run?.name;
  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const result = await json<Encoding>(
          "tokenize",
          { text, run: name ?? null },
          controller.signal,
        );
        if (!controller.signal.aborted) {
          setData(result);
          pick(0);
          fail("");
        }
      } catch (e) {
        if (!controller.signal.aborted) {
          fail((e as Error).message);
          setData(undefined);
        }
      }
    }, 180);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [text, name]);
  const id = data?.ids[index];
  return (
    <>
      <Panel
        title="Source text"
        action={<span className="muted">{text.length} / 2,048</span>}
      >
        <textarea
          aria-label="Source text"
          className="inset"
          maxLength={2048}
          rows={3}
          value={text}
          onChange={(e) => setText(e.target.value)}
        />
        {data && (
          <Stats
            items={[
              ["UTF-8 bytes", num(data.bytes.length)],
              ["Tokens", num(data.ids.length)],
              ["Bytes / token", num(data.compression, 2)],
              ["Vocabulary", num(data.vocab_size)],
            ]}
          />
        )}
      </Panel>
      <ErrorBox error={error} />
      {data && (
        <>
          <Panel
            title="Token sequence"
            action={
              <span className="muted">
                {data.backend === "hf" ? "Hugging Face" : "Reference"} BPE
              </span>
            }
          >
            <div className="tokens">
              {data.pieces.map((p, i) => (
                <button
                  className="piece"
                  key={i}
                  aria-pressed={i === index}
                  onClick={() => pick(i)}
                >
                  <strong>{visible(p)}</strong>
                  <small>{data.ids[i]}</small>
                </button>
              ))}
              {!data.ids.length && "Enter text to encode."}
            </div>
            {id !== undefined && (
              <div className="readout">
                ID {id} <span>·</span> Bytes [
                {data.piece_bytes[index].join(", ")}] <span>·</span> Frequency{" "}
                {data.frequencies[id]}
              </div>
            )}
          </Panel>
          <div className="twocol">
            <Panel
              title="UTF-8 bytes"
              action={<span className="muted">Hexadecimal</span>}
            >
              <div className="hex">
                {data.piece_bytes.map((b, i) => (
                  <button
                    key={i}
                    aria-pressed={index === i}
                    onClick={() => pick(i)}
                  >
                    {b.map((n) => n.toString(16).padStart(2, "0")).join(" ")}
                  </button>
                ))}
              </div>
            </Panel>
            <Panel
              title="Reconstructed text"
              action={
                <span className="status">
                  {data.decoded === data.text ? "Exact match" : "Mismatch"}
                </span>
              }
            >
              <p className="pad whitespace-pre-wrap wrap-anywhere">
                {data.decoded}
              </p>
            </Panel>
          </div>
          <Panel
            title="BPE merge trace"
            action={<span className="muted">In learned rank order</span>}
          >
            {data.steps.length ? (
              <div className="scroll bounded">
                <table>
                  <thead>
                    <tr>
                      <th>Left</th>
                      <th>Right</th>
                      <th>Merged piece</th>
                      <th>ID</th>
                      <th>Applications</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.steps.map((s) => (
                      <tr key={s.id}>
                        {[s.left, s.right, s.id].map((id, k) => (
                          <td key={k}>
                            <code>{visible(data.vocabulary[id])}</code>
                          </td>
                        ))}
                        <td>{s.id}</td>
                        <td>{s.count}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="pad">
                {data.backend === "hf"
                  ? "The optimized backend does not expose its merge trace."
                  : "No merges applied."}
              </p>
            )}
          </Panel>
        </>
      )}
    </>
  );
}
