import { useEffect, useRef, useState } from "react";
import { ask, getHealth, getSpecifications } from "./api.js";
import { AnswerText, MODES, Sources, Trace } from "./components.jsx";

const EXAMPLES = [
  "What is the role of the AMF?",
  "Compare the AMF in 23.501 and 24.501",
  "What does cause #9 mean in 5GMM?",
];

export default function App() {
  const [mode, setMode] = useState("react");
  const [spec, setSpec] = useState("");
  const [specs, setSpecs] = useState([]);
  const [llm, setLlm] = useState("");
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [selected, setSelected] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const endRef = useRef(null);

  useEffect(() => {
    getHealth().then((h) => setLlm(h.llm)).catch(() => setLlm(""));
    getSpecifications().then(setSpecs).catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function submit(text) {
    const q = (text ?? question).trim();
    if (!q || loading) return;
    setQuestion("");
    setError("");
    setLoading(true);
    const id = Date.now();
    setMessages((m) => [...m, { id, question: q, mode }]);
    try {
      const result = await ask({ question: q, mode, specification: mode === "pipeline" ? spec : "" });
      setMessages((m) => m.map((x) => (x.id === id ? { ...x, result } : x)));
      setSelected(id);
    } catch (e) {
      setMessages((m) => m.map((x) => (x.id === id ? { ...x, error: e.message } : x)));
    } finally {
      setLoading(false);
    }
  }

  const current = messages.find((m) => m.id === selected)?.result;

  return (
    <div className="layout">
      <header>
        <div>
          <h1>PaperLens</h1>
          <p className="muted">Questions sur les spécifications 3GPP, réponses avec sources vérifiées</p>
        </div>
        {llm && <span className="badge">{llm}</span>}
      </header>

      <main>
        <section className="chat">
          <div className="modes" role="radiogroup" aria-label="Mode">
            {MODES.map((m) => (
              <button key={m.id} role="radio" aria-checked={mode === m.id}
                className={mode === m.id ? "mode active" : "mode"}
                title={m.hint} onClick={() => setMode(m.id)}>
                {m.label}
              </button>
            ))}
            {mode === "pipeline" && (
              <select value={spec} onChange={(e) => setSpec(e.target.value)} aria-label="Spécification">
                <option value="">Toutes les spécifications</option>
                {specs.map((s) => <option key={s} value={s}>{s}</option>)}
              </select>
            )}
          </div>
          <p className="muted small">{MODES.find((m) => m.id === mode).hint}</p>

          <div className="messages">
            {!messages.length && (
              <div className="empty">
                <p>Exemples :</p>
                {EXAMPLES.map((e) => (
                  <button key={e} className="example" onClick={() => submit(e)}>{e}</button>
                ))}
              </div>
            )}
            {messages.map((m) => (
              <article key={m.id}
                className={`message ${selected === m.id ? "selected" : ""}`}
                onClick={() => m.result && setSelected(m.id)}>
                <div className="question">
                  <span className="badge small">{MODES.find((x) => x.id === m.mode).label}</span>
                  {m.question}
                </div>
                {m.result && (
                  <>
                    <AnswerText text={m.result.final_answer} />
                    <Sources sources={m.result.sources} />
                  </>
                )}
                {m.error && <p className="error">{m.error}</p>}
                {!m.result && !m.error && <p className="muted thinking">L'agent réfléchit…</p>}
              </article>
            ))}
            <div ref={endRef} />
          </div>

          {error && <p className="error">{error}</p>}

          <form className="composer" onSubmit={(e) => { e.preventDefault(); submit(); }}>
            <textarea value={question} rows={2} placeholder="Pose une question sur les spécifications…"
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); } }} />
            <button type="submit" disabled={loading || !question.trim()}>
              {loading ? "…" : "Envoyer"}
            </button>
          </form>
        </section>

        <aside className="trace">
          <h2>Raisonnement</h2>
          <Trace result={current} />
        </aside>
      </main>
    </div>
  );
}
