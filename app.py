"""Streamlit UI for the Enterprise Knowledge Assistant.  Run:  streamlit run app.py"""
from __future__ import annotations

import logging

import streamlit as st

from src.memory import ConversationMemory
from src.pipeline import RagAnswer, RagPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(page_title="Nimbus Knowledge Assistant", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading documents, building index and models (first run takes a minute)...")
def get_pipeline(force: bool = False) -> RagPipeline:
    return RagPipeline(force_reindex=force)


def render_sources(ans: dict) -> None:
    if not ans["found"]:
        return
    st.markdown("**Sources:** " + ", ".join(f"`{f}`" for f in ans["files"]))
    with st.expander("Retrieved passages (after hybrid search + reranking)"):
        st.caption(f"Standalone query used for retrieval: _{ans['standalone']}_")
        for s in ans["sources"]:
            loc = f" (page {s['page']})" if s["page"] else ""
            st.markdown(f"**{s['file']}**{loc} · rerank score `{s['score']:.2f}` · found by `{s['origin']}`")
            st.info(s["snippet"])


def to_dict(a: RagAnswer) -> dict:
    return {
        "found": a.found, "standalone": a.standalone_question, "files": a.source_files,
        "sources": [s.__dict__ for s in a.sources],
    }


# ---- session state -------------------------------------------------------------------------
if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory()
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{role, content, meta?}]

# ---- load pipeline (with graceful error) ---------------------------------------------------
try:
    pipeline = get_pipeline()
except Exception as exc:
    st.error(f"Could not initialise the knowledge base: {exc}")
    st.stop()

# ---- sidebar -------------------------------------------------------------------------------
with st.sidebar:
    st.header("📚 Knowledge Assistant")
    st.caption("Nimbus Technologies (fictional) employee help desk")
    st.metric("Documents indexed", pipeline.num_files)
    st.metric("Chunks", pipeline.num_chunks)
    st.write(f"**LLM:** {pipeline.llm.name}")
    st.write("**Retrieval:** FAISS + BM25 → RRF → cross-encoder rerank")
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.memory.clear()
        st.session_state.messages = []
        st.rerun()
    if st.button("🔄 Re-index documents", use_container_width=True):
        get_pipeline.clear()
        try:
            get_pipeline(True)
            st.success("Re-indexed.")
            st.rerun()
        except Exception as exc:
            st.error(f"Re-indexing failed: {exc}")
    st.divider()
    st.markdown("**Try asking**")
    examples = [
        "What is the leave policy?", "What about carry-forward?", "How do I reset my VPN password?",
        "What is the hotel limit for metro cities?", "What is the notice period?", "Who won the cricket world cup?",
    ]
    clicked = None
    for e in examples:
        if st.button(e, key=f"ex_{e}", use_container_width=True):
            clicked = e

# ---- chat ----------------------------------------------------------------------------------
st.title("Employee Knowledge Assistant")
st.caption("Answers are grounded in the company documents. If something isn't covered, I'll say so.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("meta"):
            render_sources(m["meta"])

prompt = st.chat_input("Ask about leave, HR, IT, travel, benefits, conduct...") or clicked
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                result = pipeline.ask(prompt, st.session_state.memory)
            meta = to_dict(result)
            if result.found:
                st.markdown(result.answer)
            else:
                st.warning(result.answer)
            render_sources(meta)
            st.session_state.messages.append({"role": "assistant", "content": result.answer, "meta": meta})
        except Exception as exc:
            logging.exception("Failed to answer")
            msg = f"Sorry, something went wrong while answering: {exc}"
            st.error(msg)
            st.session_state.messages.append({"role": "assistant", "content": msg})
