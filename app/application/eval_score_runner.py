# app/application/eval_score_runner.py
"""
Compute the evaluation metrics from results that were already produced
(no model is loaded, nothing is re-run).

Inputs:
    data/eval/gold.json                   expected sections + manual grades
    data/eval/<prefix>_<mode>.json        retrieval dumps (eval_retrieval_runner)
    data/eval/qa_results.json             QA traces (eval_qa_runner)

Output:
    data/eval/evaluation_report.md        comparison tables (Markdown)
    data/eval/evaluation_scores.json      per-question details

Retrieval metrics (20 simple questions):
    Recall@k = the expected section is present in the top-k chunks.
    MRR      = 1 / rank of the first chunk of an expected section.
    Each mode is scored without routing (all specs) and with routing
    (chunks of other specifications removed, as AnswerQuestionUseCase does).

Generation metrics (qa_results.json):
    context recall   : an expected section is among the chunks sent to the LLM
    citation precision: share of cited chunks that belong to an expected section
    citation hit     : at least one cited chunk belongs to an expected section
    valid citations  : every [S#] marker resolves to a chunk (citation_ok)
    faithfulness     : no technical term of the answer is missing from the cited chunks
    routing          : simple -> expected spec used; transversal -> both specs cited
    refusal          : out-of-scope -> refused; in-scope -> not refused
    correctness      : manual grade (1 / 0.5 / 0) stored in gold.json

Usage:
    python -m app.application.eval_score_runner
    python -m app.application.eval_score_runner --retrieval-prefix results_20_simple
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean
from typing import Any

EVAL_DIR = Path("data/eval")
MODES = ["bm25", "dense", "rrf", "rrf_rerank"]
MODE_LABELS = {
    "bm25": "BM25 seul",
    "dense": "Dense seul",
    "rrf": "Hybride (BM25 + dense, RRF)",
    "rrf_rerank": "Hybride + reranker",
}
KS = [1, 3, 5, 10]

_SPEC = re.compile(r"(\d{2}\.\d{3})")
_TERM = re.compile(r"\b[A-Z][A-Z0-9]{1,}(?:-[A-Z0-9]+)*\b")
_TERM_IGNORE = {"I", "A", "THE", "AND", "OR", "NOT", "IF", "IS", "TS", "SA"}
_MARKER = re.compile(r"\[\s*S\d+(?:\s*[,;|/&]\s*S\d+)*\s*\]", re.IGNORECASE)


# ----------------------------------------------------------------------
# Section matching
# ----------------------------------------------------------------------


def spec_number(spec: str | None) -> str | None:
    match = _SPEC.search(spec or "")
    return match.group(1) if match else None


def section_numbers(path_section: str | None) -> list[str]:
    """'5 X > 5.6 Y > 5.6.1 Overview' -> ['5', '5.6', '5.6.1']."""
    numbers = []
    for part in (path_section or "").split(">"):
        token = part.strip().split(" ")[0] if part.strip() else ""
        if token:
            numbers.append(token.rstrip("."))
    return numbers


def is_expected(spec: str | None, path_section: str | None,
                expected: list[list[str]]) -> bool:
    number = spec_number(spec)
    sections = section_numbers(path_section)
    for exp_spec, exp_section in expected:
        if number != exp_spec:
            continue
        for s in sections:
            if s == exp_section or s.startswith(exp_section + "."):
                return True
    return False


# ----------------------------------------------------------------------
# Retrieval
# ----------------------------------------------------------------------


def retrieval_scores(
    results: list[dict[str, Any]],
    gold_by_retrieval_id: dict[str, dict[str, Any]],
    routed: bool,
) -> dict[str, Any]:
    rows = []
    for r in results:
        gold = gold_by_retrieval_id.get(r["id"])
        if not gold or not gold["sections"]:
            continue
        retrieved = r["retrieved"]
        if routed:
            target = gold["sections"][0][0]
            retrieved = [c for c in retrieved
                         if spec_number(c.get("specification")) == target]
        flags = [is_expected(c.get("specification"), c.get("path_section"),
                             gold["sections"]) for c in retrieved]
        first = next((i for i, f in enumerate(flags, 1) if f), None)
        row = {"id": r["id"], "first_relevant_rank": first,
               "mrr": 1.0 / first if first else 0.0}
        for k in KS:
            row[f"recall@{k}"] = 1.0 if any(flags[:k]) else 0.0
        rows.append(row)

    summary = {key: mean(r[key] for r in rows)
               for key in [f"recall@{k}" for k in KS] + ["mrr"]} if rows else {}
    summary["n"] = len(rows)
    return {"summary": summary, "per_question": rows}


# ----------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------


def unsupported_terms(answer: str, source_text: str) -> list[str]:
    source = source_text.upper()
    found: list[str] = []
    for term in _TERM.findall(answer):
        if term in _TERM_IGNORE or term.isdigit():
            continue
        if term not in source and term not in found:
            found.append(term)
    return found


def generation_row(item: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    expected = gold["sections"]
    category = item["category"]
    subs = item["sub_answers"]

    sent = [c for sa in subs for c in sa["chunks"]]
    cited = [c for sa in subs for c in sa["chunks"] if c["rank"] in sa["cited_ranks"]]
    refused = all(sa["not_found"] for sa in subs)

    unsupported: list[str] = []
    for sa in subs:
        if sa["not_found"]:
            continue
        cited_text = " ".join(c["text"] for c in sa["chunks"]
                              if c["rank"] in sa["cited_ranks"])
        unsupported += unsupported_terms(_MARKER.sub("", sa["raw_answer"]), cited_text)

    row: dict[str, Any] = {
        "id": item["id"],
        "category": category,
        "refused": refused,
        "refusal_ok": refused if category == "out_of_scope" else not refused,
        "grade": gold.get("grade"),
    }

    if category == "out_of_scope":
        return row

    cited_ok = [is_expected(c["specification"], c["section"], expected) for c in cited]
    cited_specs = {spec_number(c["specification"]) for c in cited}

    row.update({
        "context_recall": 1.0 if any(
            is_expected(c["specification"], c["section"], expected) for c in sent
        ) else 0.0,
        "citation_precision": (sum(cited_ok) / len(cited_ok)) if cited_ok else 0.0,
        "citation_hit": 1.0 if any(cited_ok) else 0.0,
        "valid_citations": 1.0 if all(sa["citation_ok"] for sa in subs) else 0.0,
        "faithful": 1.0 if not unsupported else 0.0,
        "unsupported_terms": sorted(set(unsupported)),
        "cited_specs": sorted(s for s in cited_specs if s),
    })

    if category == "simple":
        target = expected[0][0]
        row["routing_ok"] = 1.0 if all(
            spec_number(sa["specification"]) == target for sa in subs
        ) else 0.0
    elif gold.get("both_specs"):
        row["routing_ok"] = 1.0 if {"23.501", "24.501"} <= cited_specs else 0.0
    else:
        row["routing_ok"] = None
    return row


def avg(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [r[key] for r in rows if r.get(key) is not None]
    return mean(float(v) for v in values) if values else None


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------


def pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.0f} %"


def build_report(retrieval: dict[str, Any], gen_rows: list[dict[str, Any]],
                 qa_meta: dict[str, Any], prefix: str) -> str:
    lines = ["# Résultats d'évaluation", ""]
    lines += [
        "Calculés par `python -m app.application.eval_score_runner` à partir des "
        f"fichiers `data/eval/{prefix}_<mode>.json`, `qa_results.json` et `gold.json`.",
        "",
        "## 1. Retrieval (20 questions simples, top-10)",
        "",
        "Une réponse est pertinente si le chunk appartient à une section attendue "
        "(ou une de ses sous-sections) définie dans `gold.json`.",
        "",
        "| Configuration | Routage | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        if mode not in retrieval:
            continue
        for routed in (False, True):
            s = retrieval[mode]["routed" if routed else "unrouted"]["summary"]
            if not s.get("n"):
                continue
            lines.append(
                f"| {MODE_LABELS[mode]} | {'avec' if routed else 'sans'} | "
                + " | ".join(pct(s[f"recall@{k}"]) for k in KS)
                + f" | {s['mrr']:.3f} |"
            )
    lines += [
        "",
        "« Avec routage » : les chunks des autres spécifications sont retirés du "
        "classement, comme le fait `AnswerQuestionUseCase`. Ce filtrage est appliqué "
        "aux top-10 déjà enregistrés (approximation sans nouvelle exécution).",
        "",
    ]

    lines += [
        "## 2. Génération (pipeline complet : hybride RRF + routage, "
        f"LLM `{qa_meta.get('llm_model', '?')}`)",
        "",
        "| Catégorie | n | Contexte contient la section attendue | Précision des citations "
        "| Citation correcte (≥1) | Citations valides | Fidélité (aucun terme non sourcé) "
        "| Routage correct | Refus correct | Exactitude (note manuelle) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    labels = {"simple": "Simples", "transversal": "Transversales",
              "out_of_scope": "Hors corpus"}
    groups = [(labels[c], [r for r in gen_rows if r["category"] == c])
              for c in ("simple", "transversal", "out_of_scope")]
    groups.append(("**Total**", gen_rows))
    for label, rows in groups:
        if not rows:
            continue
        lines.append(
            f"| {label} | {len(rows)} | {pct(avg(rows, 'context_recall'))} | "
            f"{pct(avg(rows, 'citation_precision'))} | {pct(avg(rows, 'citation_hit'))} | "
            f"{pct(avg(rows, 'valid_citations'))} | {pct(avg(rows, 'faithful'))} | "
            f"{pct(avg(rows, 'routing_ok'))} | {pct(avg(rows, 'refusal_ok'))} | "
            f"{pct(avg(rows, 'grade'))} |"
        )
    lines += [
        "",
        "- *Routage correct* : question simple → spécification attendue utilisée ; "
        "question transversale → les deux spécifications sont citées.",
        "- *Fidélité* : proxy automatique, aucun sigle technique de la réponse n'est "
        "absent des chunks cités.",
        "- *Exactitude* : note manuelle (1 / 0,5 / 0) dans `gold.json`.",
        "",
        "## 3. Détail par question (génération)",
        "",
        "| id | Catégorie | Contexte | Citations OK | Specs citées | Fidèle | Note | Termes non sourcés |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in gen_rows:
        if r["category"] == "out_of_scope":
            lines.append(f"| {r['id']} | hors corpus | – | – | – | – | "
                         f"{r['grade']} | refus : {'oui' if r['refused'] else 'non'} |")
            continue
        lines.append(
            f"| {r['id']} | {r['category']} | {pct(r['context_recall'])} | "
            f"{pct(r['citation_precision'])} | {', '.join(r['cited_specs'])} | "
            f"{'oui' if r['faithful'] else 'non'} | {r['grade']} | "
            f"{', '.join(r['unsupported_terms']) or '–'} |"
        )
    lines.append("")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score existing evaluation results.")
    parser.add_argument("--gold", type=Path, default=EVAL_DIR / "gold.json")
    parser.add_argument("--qa", type=Path, default=EVAL_DIR / "qa_results.json")
    parser.add_argument("--retrieval-prefix", default="results_20_simple")
    parser.add_argument("-o", "--output", type=Path, default=EVAL_DIR / "evaluation_report.md")
    args = parser.parse_args(argv)

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    gold = json.loads(args.gold.read_text(encoding="utf-8"))["questions"]
    gold_by_retrieval_id = {g["retrieval_id"]: g for g in gold.values() if "retrieval_id" in g}

    retrieval: dict[str, Any] = {}
    for mode in MODES:
        path = EVAL_DIR / f"{args.retrieval_prefix}_{mode}.json"
        if not path.is_file():
            print(f"[skip] {path} introuvable")
            continue
        results = json.loads(path.read_text(encoding="utf-8"))
        retrieval[mode] = {
            "unrouted": retrieval_scores(results, gold_by_retrieval_id, routed=False),
            "routed": retrieval_scores(results, gold_by_retrieval_id, routed=True),
        }

    qa = json.loads(args.qa.read_text(encoding="utf-8"))
    gen_rows = [generation_row(item, gold[item["id"]])
                for item in qa["results"] if item["id"] in gold]

    report = build_report(retrieval, gen_rows, qa.get("config", {}), args.retrieval_prefix)
    args.output.write_text(report, encoding="utf-8")
    args.output.with_name("evaluation_scores.json").write_text(
        json.dumps({"retrieval": retrieval, "generation": gen_rows},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(report)
    print(f"Rapport écrit dans {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
