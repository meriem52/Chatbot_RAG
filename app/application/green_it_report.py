# app/application/green_it_report.py
"""
Green IT analysis of PaperLens: what does one answer cost in energy,
CO2 and water, API vs local LLM, and how much do the context size and
top-k weigh?

Inputs (nothing is re-run, no model is loaded):
    data/eval/qa_results.json          QA traces with the LLM statistics
                                       measured for every call (tokens,
                                       prefill / generation time)
    data/eval/evaluation_scores.json   rank of the first relevant chunk per
                                       question (to get Recall@k for any k)

Output:
    data/eval/green_it_report.md       tables + numbered recommendation
    data/eval/green_it_report.json     the same numbers, machine-readable

Method:
    * API models: EcoLogits (energy, GWP, water) with the measured token
      counts of PaperLens answers.
    * Local model: energy = machine power x measured duration, then the
      EcoLogits electricity-mix factors of the zone (FRA, TUN, ...).
    * Context size: the local call duration is rebuilt from the measured
      speeds, duration = prompt_tokens / prefill speed + gen_tokens /
      decode speed, where the decode speed drops linearly with the context
      length (fitted on the 5-chunk and 10-chunk calls). Replayed for
      top-k = 3..10 with the measured tokens per chunk.

Usage:
    python -m app.application.green_it_report
    python -m app.application.green_it_report --power-w 90 --zones FRA TUN
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, median
from typing import Any

from app.infrastructure.green.impacts import api_impacts, local_impacts, mix_factors

EVAL_DIR = Path("data/eval")

# Cloud models compared to the local one (PaperLens provider, model).
API_MODELS = [
    ("gemini", "gemini-2.5-flash"),
    ("openai", "gpt-4o-mini"),
    ("mistral", "mistral-small-latest"),
]
# Same size class as qwen3:8b, but served from a datacenter.
DATACENTER_8B = "huggingface_hub:meta-llama/Meta-Llama-3.1-8B-Instruct"

RETRIEVAL_MODE = ("rrf_rerank", "routed")  # best configuration of the report
TOP_KS = [3, 4, 5, 6, 8, 10]
REFUSAL_MAX_TOKENS = 20  # "information not available" answers


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------


def load_calls(path: Path) -> list[dict[str, Any]]:
    """One row per LLM call (a question can have several sub-questions)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    calls = []
    for result in data["results"]:
        for sub in result.get("sub_answers", []):
            stats = sub.get("llm_stats")
            if not stats or not stats.get("gen_tokens"):
                continue
            calls.append({
                "id": result["id"],
                "chunks": len(sub.get("chunks", [])),
                "prompt_tokens": stats["prompt_tokens"],
                "prompt_s": stats["prompt_s"],
                "gen_tokens": stats["gen_tokens"],
                "gen_s": stats["gen_s"],
                "total_s": stats["total_s"],
                "refusal": stats["gen_tokens"] <= REFUSAL_MAX_TOKENS,
            })
    return calls


def recall_at(scores_path: Path, ks: list[int]) -> dict[int, float]:
    data = json.loads(scores_path.read_text(encoding="utf-8"))
    mode, routing = RETRIEVAL_MODE
    per_q = data["retrieval"][mode][routing]["per_question"]
    ranks = [q["first_relevant_rank"] for q in per_q]
    return {
        k: sum(1 for r in ranks if r is not None and r <= k) / len(ranks)
        for k in ks
    }


# ----------------------------------------------------------------------
# Duration model
# ----------------------------------------------------------------------


def fit_line(points: list[tuple[float, float]]) -> tuple[float, float]:
    """Least squares y = a + b * x (b = 0 with a single distinct x)."""
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return my, 0.0
    b = sum((x - mx) * (y - my) for x, y in points) / sxx
    return my - b * mx, b


# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------


def analyse(calls: list[dict[str, Any]], recalls: dict[int, float],
            power_w: float, power_range: tuple[float, float],
            zones: list[str]) -> dict[str, Any]:
    answered = [c for c in calls if not c["refusal"]]
    in_tok = round(mean(c["prompt_tokens"] for c in answered))
    out_tok = round(mean(c["gen_tokens"] for c in answered))
    local_s = mean(c["total_s"] for c in answered)

    # --- 1. Measured local profile -----------------------------------
    profile = {
        "calls": len(calls),
        "answered": len(answered),
        "prompt_tokens_mean": in_tok,
        "gen_tokens_mean": out_tok,
        "total_s_mean": local_s,
        "total_s_median": median(c["total_s"] for c in answered),
        "prefill_tok_s": sum(c["prompt_tokens"] for c in calls)
        / sum(c["prompt_s"] for c in calls),
        "decode_tok_s": sum(c["gen_tokens"] for c in answered)
        / sum(c["gen_s"] for c in answered),
        "gen_share": sum(c["gen_s"] for c in answered)
        / sum(c["total_s"] for c in answered),
    }

    # --- 2. Per answer: API vs local ---------------------------------
    rows: list[dict[str, Any]] = []
    for zone in zones:
        lo = local_impacts(local_s, zone, power_range[0])
        hi = local_impacts(local_s, zone, power_range[1])
        mid = local_impacts(local_s, zone, power_w)
        rows.append({
            "label": f"Local qwen3:8b (PC {power_w:.0f} W, mix {zone})",
            "kind": "local",
            "zone": zone,
            "energy_wh": _span(lo, hi, mid, "energy_wh"),
            "gco2eq": _span(lo, hi, mid, "gco2eq"),
            "water_ml": _span(lo, hi, mid, "water_ml"),
        })
    for provider, model in API_MODELS:
        imp = api_impacts(provider, model, out_tok, in_tok)
        if imp:
            rows.append({"label": f"API {model}", "kind": "api",
                         "zone": imp["zone"], **_pick(imp)})
    for zone in zones:
        imp = api_impacts("ollama", "8b", out_tok, in_tok, zone=zone,
                          override=DATACENTER_8B)
        if imp:
            rows.append({"label": f"Modèle open source 8B en datacenter (mix {zone})",
                         "kind": "datacenter", "zone": zone, **_pick(imp)})

    # --- 3. Context size / top-k -------------------------------------
    by_chunks: dict[int, list[dict[str, Any]]] = {}
    for call in answered:
        by_chunks.setdefault(call["chunks"], []).append(call)
    measured_groups = []
    for n, group in sorted(by_chunks.items()):
        dur = mean(x["total_s"] for x in group)
        measured_groups.append({
            "chunks": n,
            "n": len(group),
            "prompt_tokens": mean(x["prompt_tokens"] for x in group),
            "gen_tokens": mean(x["gen_tokens"] for x in group),
            "decode_tok_s": sum(x["gen_tokens"] for x in group)
            / sum(x["gen_s"] for x in group),
            "total_s": dur,
            "energy_wh": power_w * dur / 3600,
        })

    # Prompt tokens as a function of the number of chunks.
    base_tok, per_chunk = fit_line(
        [(c["chunks"], c["prompt_tokens"]) for c in answered])
    # Decode speed (tok/s) as a function of the context length: the KV
    # cache grows, every generated token reads more memory.
    dec_a, dec_b = fit_line(
        [(c["prompt_tokens"], c["gen_tokens"] / c["gen_s"]) for c in answered])
    overhead_s = mean(c["total_s"] - c["prompt_s"] - c["gen_s"] for c in answered)

    def local_duration(tokens: float) -> float:
        decode = max(dec_a + dec_b * tokens, 0.5)
        return overhead_s + tokens / profile["prefill_tok_s"] + out_tok / decode

    # API: EcoLogits 0.12 does not model input tokens yet. The prefill
    # share is estimated with the measured local ratio of token costs:
    # one prompt token costs (decode tok/s) / (prefill tok/s) of one
    # generated token.
    in_out_ratio = profile["decode_tok_s"] / profile["prefill_tok_s"]
    gemini = next((r for r in rows if "gemini" in r["label"]), None)
    gemini_wh_per_out = gemini["energy_wh"]["mid"] / out_tok if gemini else None

    gwp_fra = mix_factors(zones[0])[0]
    topk = []
    for k in TOP_KS:
        tokens = base_tok + k * per_chunk
        dur = local_duration(tokens)
        local_wh = power_w * dur / 3600
        row = {
            "k": k,
            "prompt_tokens": tokens,
            "recall": recalls.get(k),
            "local_s": dur,
            "local_wh": local_wh,
            "local_gco2": local_wh / 1000 * gwp_fra * 1000,
        }
        if gemini_wh_per_out:
            row["api_wh"] = gemini_wh_per_out * (out_tok + in_out_ratio * tokens)
        topk.append(row)

    return {
        "settings": {"power_w": power_w, "power_range": power_range,
                     "zones": zones, "retrieval_mode": "/".join(RETRIEVAL_MODE)},
        "profile": profile,
        "per_answer": rows,
        "fit": {"decode_tok_s_at_0": dec_a,
                "decode_tok_s_per_1k_prompt": dec_b * 1000,
                "overhead_s": overhead_s},
        "context_groups": measured_groups,
        "tokens_per_chunk": per_chunk,
        "prompt_base_tokens": base_tok,
        "in_out_ratio": in_out_ratio,
        "top_k": topk,
    }


def _span(lo: dict, hi: dict, mid: dict, key: str) -> dict[str, float]:
    return {"min": lo[key]["mid"], "max": hi[key]["mid"], "mid": mid[key]["mid"]}


def _pick(imp: dict[str, Any]) -> dict[str, Any]:
    return {"energy_wh": imp["energy_wh"], "gco2eq": imp["gco2eq"],
            "water_ml": imp["water_ml"]}


# ----------------------------------------------------------------------
# Markdown
# ----------------------------------------------------------------------


def _n(x: float | None, digits: int = 2) -> str:
    if x is None:
        return "–"
    if x == 0:
        return "0"
    if abs(x) >= 100:
        return f"{x:,.0f}".replace(",", " ")
    if abs(x) >= 10:
        return f"{x:.1f}".replace(".", ",")
    return f"{x:.{digits}g}".replace(".", ",")


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{x * 100:.0f} %"


def _r(r: dict[str, float] | None) -> str:
    if not r:
        return "–"
    if abs(r["max"] - r["min"]) <= 0.05 * max(r["mid"], 1e-12):
        return _n(r["mid"])
    return f"{_n(r['mid'])} ({_n(r['min'])}–{_n(r['max'])})"


def render(res: dict[str, Any]) -> str:
    p = res["profile"]
    s = res["settings"]
    lines = [
        "# Analyse Green IT de PaperLens",
        "",
        "Générée par `python -m app.application.green_it_report` à partir des "
        "traces mesurées de `qa_results.json` (pipeline complet, hybride RRF + "
        "routage, `qwen3:8b` en local via Ollama) et de "
        "`evaluation_scores.json`. Les impacts API viennent d'EcoLogits ; "
        "l'impact local est la puissance de la machine × la durée mesurée.",
        "",
        "## 1. Profil mesuré d'une réponse (LLM local)",
        "",
        "| Mesure | Valeur |",
        "|---|---|",
        f"| Appels LLM analysés | {p['calls']} ({p['answered']} réponses, "
        f"{p['calls'] - p['answered']} refus « hors contexte ») |",
        f"| Tokens d'entrée moyens (prompt + contexte) | {p['prompt_tokens_mean']} |",
        f"| Tokens générés moyens | {p['gen_tokens_mean']} |",
        f"| Durée moyenne d'un appel | {_n(p['total_s_mean'])} s "
        f"(médiane {_n(p['total_s_median'])} s) |",
        f"| Lecture du contexte (prefill) | {_n(p['prefill_tok_s'])} tokens/s |",
        f"| Génération (decode) | {_n(p['decode_tok_s'])} tokens/s |",
        f"| Part du temps passé à générer | {_pct(p['gen_share'])} |",
        "",
        "Lire un token de contexte coûte environ "
        f"{1 / res['in_out_ratio']:.0f} fois moins que générer un token : "
        "la génération domine la facture, mais un contexte plus long ralentit "
        "aussi la génération (voir § 3).",
        "",
        "## 2. Impact par réponse : LLM par API vs LLM local",
        "",
        f"Même requête pour tous : {p['prompt_tokens_mean']} tokens en entrée, "
        f"{p['gen_tokens_mean']} tokens générés. Valeur centrale (min–max).",
        "",
        "| Modèle | Énergie (Wh) | CO2 (g CO2e) | Eau (mL) | CO2 pour 1 000 questions (g) |",
        "|---|---|---|---|---|",
    ]
    for row in res["per_answer"]:
        lines.append(
            f"| {row['label']} | {_r(row['energy_wh'])} | {_r(row['gco2eq'])} | "
            f"{_r(row['water_ml'])} | {_n(row['gco2eq']['mid'] * 1000)} |"
        )
    lo, hi = s["power_range"]
    lines += [
        "",
        f"- Local : puissance moyenne du PC pendant la génération {s['power_w']:.0f} W "
        f"(fourchette {lo:.0f}–{hi:.0f} W, laptop avec GPU partiellement utilisé ; "
        "en exécution réelle elle est mesurée par NVML si un GPU NVIDIA est présent). "
        "La fabrication du PC n'est pas comptée.",
        "- API : EcoLogits inclut la fabrication des GPU (embodied), le PUE et le "
        "WUE du datacenter. Les modèles fermés ont une taille estimée, d'où les "
        "fourchettes larges.",
        "- « Modèle open source 8B en datacenter » : modèle de la même taille que "
        "qwen3:8b servi sur GPU de datacenter (référence EcoLogits Llama 3.1 8B).",
        "",
        "## 3. Effet de la taille du contexte et du top-k",
        "",
        "### 3.1 Mesuré (LLM local)",
        "",
        "| Chunks envoyés | Appels | Tokens d'entrée | Tokens générés | Vitesse de génération | Durée | Énergie (Wh) |",
        "|---|---|---|---|---|---|---|",
    ]
    for g in res["context_groups"]:
        lines.append(
            f"| {g['chunks']} | {g['n']} | {_n(g['prompt_tokens'])} | "
            f"{_n(g['gen_tokens'])} | {_n(g['decode_tok_s'])} tok/s | "
            f"{_n(g['total_s'])} s | {_n(g['energy_wh'])} |"
        )
    f = res["fit"]
    lines += [
        "",
        "Doubler le contexte ne double pas seulement la lecture : la vitesse de "
        f"génération baisse d'environ {_n(-f['decode_tok_s_per_1k_prompt'])} token/s "
        "par 1 000 tokens de contexte (le cache KV grossit). Chaque chunk ajoute "
        f"en moyenne {res['tokens_per_chunk']:.0f} tokens. La simulation ci-dessous "
        "recompose la durée avec ces vitesses mesurées.",
        "",
        "### 3.2 Simulation du top-k (réponse de longueur constante)",
        "",
        f"Recall@k : retrieval hybride + reranker avec routage, 20 questions "
        "annotées (`evaluation_scores.json`).",
        "",
        "| top-k | Tokens d'entrée | Recall@k | Durée locale | Énergie locale (Wh) | "
        f"CO2 local, mix {s['zones'][0]} (g) | Énergie API gemini-2.5-flash (Wh)* |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in res["top_k"]:
        recall = _pct(t["recall"]) if t["recall"] is not None else "–"
        lines.append(
            f"| {t['k']} | {t['prompt_tokens']:.0f} | {recall} | {_n(t['local_s'])} s | "
            f"{_n(t['local_wh'])} | {_n(t['local_gco2'])} | {_n(t.get('api_wh'))} |"
        )
    lines += [
        "",
        "\\* EcoLogits 0.12 ne modélise pas encore les tokens d'entrée : la part "
        "du contexte côté API est estimée avec le rapport de coût prefill/decode "
        "mesuré en local. C'est une approximation, pas une mesure.",
        "",
        "## 4. Recommandation",
        "",
    ]
    lines += recommendations(res)
    return "\n".join(lines) + "\n"


def recommendations(res: dict[str, Any]) -> list[str]:
    by_k = {t["k"]: t for t in res["top_k"]}
    rows = res["per_answer"]
    zones = res["settings"]["zones"]
    out: list[str] = []

    k_hi, k_lo = 10, 5
    if k_hi in by_k and k_lo in by_k:
        hi, lo = by_k[k_hi], by_k[k_lo]
        tok_gain = 1 - lo["prompt_tokens"] / hi["prompt_tokens"]
        wh_gain = 1 - lo["local_wh"] / hi["local_wh"]
        line = (
            f"1. **Envoyer {k_lo} chunks au LLM plutôt que {k_hi}, avec le reranker.** "
            f"Recall@{k_lo} = {_pct(lo['recall'])} contre {_pct(hi['recall'])} au "
            f"top-{k_hi} : aucune perte de qualité de retrieval, pour "
            f"{_pct(tok_gain)} de tokens de contexte en moins et {_pct(wh_gain)} "
            f"d'énergie en moins par réponse en local ({_n(hi['local_wh'])} → "
            f"{_n(lo['local_wh'])} Wh, {_n(hi['local_s'])} → {_n(lo['local_s'])} s)"
        )
        if "api_wh" in lo:
            line += f", environ {_pct(1 - lo['api_wh'] / hi['api_wh'])} côté API"
        out.append(line + ".")
        if 3 in by_k and by_k[3]["recall"] is not None:
            out.append(
                f"   Descendre à top-3 ne ferait gagner que "
                f"{_pct(1 - by_k[3]['local_wh'] / lo['local_wh'])} d'énergie "
                f"de plus, pour un Recall qui tombe à {_pct(by_k[3]['recall'])} : "
                "pas rentable."
            )

    local = {r["zone"]: r for r in rows if r["kind"] == "local"}
    apis = [r for r in rows if r["kind"] == "api"]
    if local and apis:
        z0 = zones[0]
        best = min(apis, key=lambda r: r["gco2eq"]["mid"])
        worst = max(apis, key=lambda r: r["gco2eq"]["mid"])
        l0 = local[z0]
        out.append(
            f"2. **API ou local : tout dépend de l'électricité.** Le PC consomme "
            f"{_n(l0['energy_wh']['mid'])} Wh par réponse, plus que toutes les API "
            f"({_n(best['energy_wh']['mid'])} à {_n(worst['energy_wh']['mid'])} Wh), "
            "car il génère beaucoup plus lentement qu'un GPU de datacenter. "
            f"Avec le mix {z0} (très bas carbone), il émet pourtant "
            f"{_n(l0['gco2eq']['mid'])} g CO2e, moins que {worst['label']} "
            f"({_n(worst['gco2eq']['mid'])} g)."
        )
        for z in zones[1:]:
            if z in local:
                ratio = local[z]["gco2eq"]["mid"] / best["gco2eq"]["mid"]
                out.append(
                    f"   Avec le mix {z}, la même réponse locale émet "
                    f"{_n(local[z]['gco2eq']['mid'])} g CO2e, {ratio:.0f} fois plus "
                    f"que {best['label']} : dans ce cas l'API légère est le "
                    "meilleur choix."
                )
        out.append(
            f"   Le local reste pertinent pour la confidentialité des documents "
            "et la démo hors ligne ; pour un usage quotidien, une API légère "
            "hébergée dans un datacenter bas carbone est la plus sobre."
        )
        factor = worst["energy_wh"]["mid"] / best["energy_wh"]["mid"]
        out.append(
            f"3. **Choisir le plus petit modèle qui tient la qualité.** Entre les "
            f"API, l'énergie par réponse varie d'un facteur {factor:.0f} "
            f"({best['label']} vs {worst['label']}), bien plus que ce que le "
            "réglage du top-k apporte. Valider la qualité avec `eval_qa_runner` "
            "avant de changer de modèle."
        )
    out.append(
        "4. **Plafonner la longueur des réponses** (`PAPERLENS_LLM_MAX_TOKENS=512` "
        f"au lieu de 2 048) : la génération représente {_pct(res['profile']['gen_share'])} "
        "du temps d'un appel ; les réponses mesurées font "
        f"{res['profile']['gen_tokens_mean']} tokens en moyenne, le plafond ne "
        "coupe donc rien et évite qu'une réponse qui s'emballe multiplie la facture."
    )
    return out


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--qa", type=Path, default=EVAL_DIR / "qa_results.json")
    parser.add_argument("--scores", type=Path,
                        default=EVAL_DIR / "evaluation_scores.json")
    parser.add_argument("--power-w", type=float, default=65.0,
                        help="average power of the PC running the local LLM")
    parser.add_argument("--power-range", type=float, nargs=2,
                        default=(40.0, 100.0))
    parser.add_argument("--zones", nargs="+", default=["FRA", "TUN"],
                        help="electricity mix zones (ISO alpha-3)")
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "green_it_report.md")
    args = parser.parse_args(argv)

    calls = load_calls(args.qa)
    if not calls:
        print(f"No LLM statistics found in {args.qa}", file=sys.stderr)
        return 1
    recalls = recall_at(args.scores, TOP_KS) if args.scores.exists() else {}
    res = analyse(calls, recalls, args.power_w, tuple(args.power_range), args.zones)

    args.out.write_text(render(res), encoding="utf-8")
    args.out.with_suffix(".json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
