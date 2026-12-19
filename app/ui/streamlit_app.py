# app/ui/streamlit_app.py
"""
Streamlit interface for PaperLens.

Run from the project root:
    streamlit run app/ui/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Make the project root importable when launched with `streamlit run`.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.application.answer_question import Answer, SubAnswer  # noqa: E402
from app.application.ask_cli import build_use_case  # noqa: E402
from app.config.settings import settings  # noqa: E402
from app.domain.exceptions import LLMError  # noqa: E402
from app.infrastructure.llm.factory import describe_llm  # noqa: E402
from app.infrastructure.green.impacts import format_impacts  # noqa: E402

SPEC_CHOICES = {
    "Toutes les spécifications": None,
    "TS 23.501 (architecture)": "23.501",
    "TS 24.501 (NAS)": "24.501",
}

EXAMPLES = [
    "What is the role of the AMF?",
    "What does cause #9 mean in 5GMM?",
    "Describe the registration procedure and the NAS messages exchanged between the UE and the AMF.",
    "What is the recommended price of a 5G smartphone?",
]


@st.cache_resource(show_spinner="Chargement du modèle d'embedding et de l'index...")
def load_pipeline():
    """Load heavy resources once per Streamlit server process."""
    use_case, router, qdrant = build_use_case()
    return use_case, router, qdrant


def render_sub_answer(sa: SubAnswer, index: int, total: int) -> None:
    """Render one sub-question block: routing, answer, chunks."""
    if total > 1:
        st.subheader(f"Sous-question {index} : {sa.sub.question}")

    scope = sa.routing.specification or "toutes les spécifications"
    st.caption(
        f"Routage : {scope} · {sa.routing.selected} chunks envoyés au LLM · "
        f"{sa.routing.eligible_candidates} éligibles sur "
        f"{sa.routing.candidates_scanned} candidats · quota : {sa.routing.quota}"
    )

    if sa.not_found:
        st.warning(sa.final_answer)
    else:
        st.markdown(sa.final_answer)

    if sa.llm_stats:
        st.caption(
            f"LLM {sa.llm_stats.get('provider', 'ollama')}"
            f" / {sa.llm_stats.get('model', '')} : "
            f"{sa.llm_stats.get('gen_tokens', 0)} tokens générés "
            f"en {sa.llm_stats.get('gen_s', 0):.1f} s"
        )
        if sa.llm_stats.get("impacts"):
            st.caption(
                "Impact estimé : "
                + format_impacts(sa.llm_stats["impacts"])
            )

    with st.expander(f"Chunks transmis au LLM ({len(sa.chunks)})", expanded=False):
        if not sa.chunks:
            st.write("Aucun chunk retenu.")
        for item in sa.chunks:
            c = item.chunk
            cited = "✅ cité" if item.rank in sa.cited_ranks else "non cité"
            pages = ", ".join(str(p) for p in c.pages) or "n/a"
            st.markdown(
                f"**[S{item.rank}]** {c.specification} · p. {pages} · "
                f"§ {c.section}  \n"
                f"score RRF : {item.score:.4f} · {cited}"
            )
            st.text_area(
                label=f"Texte S{item.rank}",
                value=c.text,
                height=150,
                key=f"chunk_{index}_{item.rank}_{c.chunk_id}",
                label_visibility="collapsed",
            )


def render_answer(answer: Answer) -> None:
    st.header("Réponse")
    total = len(answer.sub_answers)

    for i, sa in enumerate(answer.sub_answers, 1):
        render_sub_answer(sa, i, total)
        if total > 1:
            st.divider()

    if total > 1:
        st.header("Réponse finale")
        st.markdown(answer.final_answer)


def main() -> None:
    st.set_page_config(page_title="PaperLens – 3GPP", page_icon="📡", layout="wide")
    st.title("PaperLens : questions sur les spécifications 3GPP")
    st.caption("Réponses fondées uniquement sur les chunks retrouvés. Sources : spécification, section, pages.")

    try:
        use_case, router, _qdrant = load_pipeline()
    except FileNotFoundError as exc:
        st.error(f"Fichier introuvable : {exc}")
        st.stop()
    except LLMError as exc:
        st.error(f"Configuration LLM invalide : {exc}")
        st.stop()

    with st.sidebar:
        st.header("Paramètres")
        spec_label = st.selectbox("Spécification", list(SPEC_CHOICES))
        spec = SPEC_CHOICES[spec_label]
        st.caption("Disponibles : " + ", ".join(router.available()))
        st.caption(f"LLM : {describe_llm(settings)}")

        st.header("Exemples")
        for example in EXAMPLES:
            if st.button(example, use_container_width=True):
                st.session_state["question"] = example

    question = st.text_area(
        "Question (en anglais)",
        key="question",
        height=80,
        placeholder="What is the role of the AMF?",
    )

    if st.button("Répondre", type="primary", disabled=not question.strip()):
        with st.spinner("Recherche et génération en cours..."):
            try:
                answer = use_case.run(question, spec)
            except ValueError as exc:
                st.error(str(exc))
                st.stop()
            except LLMError as exc:
                st.error(f"Erreur LLM : {exc}")
                st.stop()

        render_answer(answer)


if __name__ == "__main__":
    main()