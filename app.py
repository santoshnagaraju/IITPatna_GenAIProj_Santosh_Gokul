"""Streamlit UI for the Enterprise Knowledge Assistant.   Run:  streamlit run app.py"""
from __future__ import annotations

import logging
import uuid

import streamlit as st

from src.llm import LLMUnavailableError
from src.pipeline import RagAnswer, RagAssistant

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
st.set_page_config(page_title="Nimbus Knowledge Assistant", page_icon="📚", layout="wide")

EXAMPLES = [
    "What is the leave policy?", "What about carry-forward?", "How do I reset my VPN password?",
    "What is the hotel limit for metro cities?", "What is the notice period after confirmation?",
    "Who won the cricket world cup?",
]


@st.cache_resource(show_spinner="Loading documents, index and models (the first start takes a minute)...")
def get_assistant(force_reindex: bool = False) -> RagAssistant:
    return RagAssistant(force_reindex=force_reindex)


def new_conversation() -> None:
    st.session_state.thread_id = str(uuid.uuid4())  # new LangGraph memory thread
    st.session_state.messages = []                   # what the UI displays


def render_details(a: dict) -> None:
    if a["found"]:
        st.markdown("**Sources:** " + ", ".join(f"`{f}`" for f in a["sources"]))
    for w in a["warnings"]:
        st.caption(f"⚠️ {w}")
    with st.expander("How this answer was produced"):
        st.markdown(
            f"- Retrieval query (after rewriting): _{a['standalone_question']}_\n"
            f"- Hybrid search candidates: **{a['candidates']}** → after reranking: **{len(a['passages'])}**\n"
            f"- Groundedness (answer sentences matched to a source): **{a['groundedness']:.0%}**\n"
            f"- Total time: **{sum(a['latency'].values()):.2f} s**"
        )
        st.dataframe({"stage": list(a["latency"]), "seconds": list(a["latency"].values())},
                     hide_index=True, use_container_width=True)
        for p in a["passages"]:
            page = f", page {p['page']}" if p["page"] else ""
            mark = "✅ cited" if p["cited"] else "not cited"
            st.markdown(f"**{p['file']}**{page} · rerank score `{p['rerank_score']}` · {mark}")
            st.info(p["text"])


if "thread_id" not in st.session_state:
    new_conversation()

try:
    assistant = get_assistant()
except LLMUnavailableError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:
    st.error(f"Could not initialise the knowledge base: {exc}")
    st.stop()

# ---- sidebar -------------------------------------------------------------------------------
with st.sidebar:
    st.header("📚 Knowledge Assistant")
    st.caption("Nimbus Technologies (fictional) employee help desk")
    c1, c2 = st.columns(2)
    c1.metric("Documents", assistant.num_files)
    c2.metric("Chunks", assistant.num_chunks)
    st.write(f"**LLM:** {assistant.llm_name}")
    st.write("**Pipeline:** query rewriting → FAISS + BM25 (Ensemble) → cross-encoder rerank → "
             "grounded answer → citation check (LangGraph)")
    if st.button("🗑️ Clear conversation", use_container_width=True):
        new_conversation()
        st.rerun()
    if st.button("🔄 Re-index documents", use_container_width=True):
        get_assistant.clear()
        try:
            get_assistant(True)
            new_conversation()
            st.success("Documents re-indexed.")
        except Exception as exc:
            st.error(f"Re-indexing failed: {exc}")
    st.divider()
    st.markdown("**Try asking**")
    clicked = next((e for e in EXAMPLES if st.button(e, key=f"ex_{e}", use_container_width=True)), None)

# ---- chat ----------------------------------------------------------------------------------
st.title("Employee Knowledge Assistant")
st.caption("Answers come only from the company documents. If something is not covered, I will say so.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m.get("details") and not m["details"]["found"]:
            st.warning(m["content"])
        else:
            st.markdown(m["content"])
        if m.get("details"):
            render_details(m["details"])

prompt = st.chat_input("Ask about leave, HR, IT, travel, benefits, conduct...") or clicked
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the documents..."):
                result: RagAnswer = assistant.ask(prompt, st.session_state.thread_id)
            details = result.model_dump()
            (st.markdown if result.found else st.warning)(result.answer)
            render_details(details)
            st.session_state.messages.append({"role": "assistant", "content": result.answer, "details": details})
        except Exception as exc:
            logging.exception("Failed to answer")
            msg = f"Sorry, something went wrong while answering: {exc}"
            st.error(msg)
            st.session_state.messages.append({"role": "assistant", "content": msg})
