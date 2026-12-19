import { useState } from "react";

export const MODES = [
  { id: "react", label: "ReAct", hint: "Thought → Action → Observation, trace visible" },
  { id: "agent", label: "Agent SDK", hint: "OpenAI Agents SDK, l'agent choisit ses recherches" },
  { id: "pipeline", label: "Pipeline", hint: "Plan → retrieval → réponse (mode classique)" },
];

// apply_citations writes "(Source: TS 23.501, p. 42, § 5.21)".
const SOURCE = /(\(Sources? ?: [^)]*\))/g;
const IS_SOURCE = /^\(Sources? ?: /;

/** Answer text where "(Source : ...)" groups become small badges. */
export function AnswerText({ text }) {
  return (
    <p className="answer-text">
      {text.split(SOURCE).map((part, i) =>
        IS_SOURCE.test(part) ? (
          <span key={i} className="cite">{part.replace(IS_SOURCE, "").slice(0, -1)}</span>
        ) : (
          <span key={i}>{part}</span>
        ),
      )}
    </p>
  );
}

export function Sources({ sources }) {
  if (!sources.length) return null;
  return (
    <details className="sources">
      <summary>{sources.length} source{sources.length > 1 ? "s" : ""} vérifiée{sources.length > 1 ? "s" : ""}</summary>
      <ul>
        {sources.map((s) => (
          <li key={`${s.rank}-${s.section}`}>
            <div className="source-head">
              <span className="marker">S{s.rank}</span>
              <strong>{s.specification}</strong>
              <span className="muted">
                {s.pages.length ? `p. ${s.pages.join(", ")}` : "page inconnue"}
              </span>
            </div>
            <div className="muted small">{s.section.split(">").pop().trim()}</div>
            <p className="source-text">{s.text}</p>
          </li>
        ))}
      </ul>
    </details>
  );
}

function ReactStep({ step }) {
  const [open, setOpen] = useState(false);
  const finish = step.action === "finish";
  return (
    <li className={`step ${finish ? "step-finish" : ""}`}>
      <div className="step-index">{step.index}</div>
      <div className="step-body">
        <div className="row thought"><span className="tag">Thought</span>{step.thought || <em className="muted">(vide)</em>}</div>
        <div className="row action">
          <span className="tag">Action</span>
          <code>{finish ? "finish" : `${step.action}[${step.action_input}]`}</code>
        </div>
        {!finish && (
          <div className="row observation">
            <span className="tag">Observation</span>
            <span>
              {step.ranks.length
                ? `${step.ranks.length} chunks (${step.ranks.map((r) => `S${r}`).join(", ")})`
                : step.observation.slice(0, 160)}
              {step.observation && (
                <button className="link" onClick={() => setOpen(!open)}>
                  {open ? "masquer" : "voir"}
                </button>
              )}
            </span>
          </div>
        )}
        {open && <pre className="observation-text">{step.observation}</pre>}
      </div>
    </li>
  );
}

/** Steps of the chosen mode: ReAct steps, agent searches or sub-questions. */
export function Trace({ result }) {
  if (!result) {
    return <p className="muted">Pose une question pour voir le raisonnement de l'agent.</p>;
  }
  const { trace, mode } = result;
  if (!trace.length) return <p className="muted">Aucune étape.</p>;

  if (mode === "react") {
    return <ol className="steps">{trace.map((s) => <ReactStep key={s.index} step={s} />)}</ol>;
  }
  if (mode === "agent") {
    return (
      <ol className="steps">
        {trace.map((s, i) => (
          <li key={i} className="step">
            <div className="step-index">{i + 1}</div>
            <div className="step-body">
              <div className="row action"><span className="tag">Tool</span>
                <code>search_specifications("{s.query}"{s.specification ? `, ${s.specification}` : ""})</code>
              </div>
              <div className="row observation"><span className="tag">Résultat</span>
                {s.ranks.length ? s.ranks.map((r) => `S${r}`).join(", ") : "aucun chunk"}
              </div>
            </div>
          </li>
        ))}
      </ol>
    );
  }
  return (
    <ol className="steps">
      {trace.map((s, i) => (
        <li key={i} className="step">
          <div className="step-index">{i + 1}</div>
          <div className="step-body">
            <div className="row thought"><span className="tag">Sous-question</span>{s.question}</div>
            <div className="row action"><span className="tag">Routage</span>
              {s.specification || "toutes les spécifications"} · {s.chunks} chunks
            </div>
          </div>
        </li>
      ))}
    </ol>
  );
}
