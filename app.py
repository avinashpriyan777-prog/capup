"""Streamlit Capstone App: Career & Study AI Copilot (LLM + Prompts + RAG + Tools + Agent)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from capstone_core import CapstoneCopilot

st.set_page_config(page_title="Career & Study AI Copilot — Capstone", page_icon="🎓", layout="wide")

if "copilot" not in st.session_state:
    st.session_state.copilot = CapstoneCopilot()

copilot: CapstoneCopilot = st.session_state.copilot

with st.sidebar:
    st.title("🎓 Capstone Controls")
    provider = st.selectbox("LLM Provider", ["auto", "gemini", "openai"], index=0)
    api_key = st.text_input("Optional API Key", type="password", placeholder="Uses Demo Mode if blank")

    st.subheader("📊 Telemetry")
    t = copilot.telemetry
    c1, c2 = st.columns(2)
    c1.metric("In Tokens", t.input_tokens)
    c2.metric("Out Tokens", t.output_tokens)
    st.metric("Est. Cost (USD)", f"${t.cost_usd:.5f}")
    st.info(f"Indexed RAG Chunks: {len(copilot.kb.chunks)}")

st.title("🎓 Career & Study AI Copilot")
st.caption("Codomax GenAI Capstone — Integrating LLM APIs, Prompt Engineering, RAG, Tools & AI Agents")

tab_agent, tab_rag, tab_toolkit, tab_tasks = st.tabs(
    ["🤖 Agent Copilot", "📚 Document RAG Q&A", "🛠️ ATS & Interview Toolkit", "✅ Study Tracker DB"]
)

with tab_agent:
    goal = st.text_input(
        "Give the AI Agent a multi-step goal:",
        placeholder="e.g., Add study goal: Practice RAG system design with High priority and quiz me on Transformers",
    )
    if st.button("Run Agent", type="primary") and goal.strip():
        try:
            out = copilot.run_agent(goal, api_key=api_key, provider=provider)
            st.markdown(out["answer"])
            with st.expander("Agent Execution Trace (Understand → Decide → Tool → Process → Respond)", expanded=True):
                for step in out["trace"]:
                    st.json(step)
        except ValueError as err:
            st.error(str(err))

with tab_rag:
    uploaded = st.file_uploader("Upload additional .txt or .md study notes", type=["txt", "md"], accept_multiple_files=True)
    if uploaded and st.button("Index Uploaded Notes"):
        docs = [(f.name, f.read().decode("utf-8", errors="ignore")) for f in uploaded]
        count = copilot.kb.index_docs(docs)
        st.success(f"Re-indexed {count} chunks.")

    q = st.text_input("Ask a document-grounded question:", placeholder="How should I structure an ATS resume bullet?")
    if st.button("Ask RAG") and q.strip():
        res = copilot.tool_rag_answer(q, api_key=api_key, provider=provider)
        st.markdown(res["answer"])
        for cit in res["citations"]:
            st.caption(f"Source: `{cit['chunk_id']}` (similarity `{cit['score']}`): {cit['text']}")

with tab_toolkit:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("ATS Resume Bullet Optimizer (JSON)")
        raw_b = st.text_area("Raw bullet", value="Built a python chatbot with RAG and APIs.")
        if st.button("Optimize Bullet"):
            st.json(copilot.tool_optimize_resume_bullet(raw_b, api_key=api_key, provider=provider))
    with col_b:
        st.subheader("Interview Quiz Generator (JSON)")
        topic = st.text_input("Topic", value="Retrieval-Augmented Generation")
        if st.button("Generate Quiz"):
            st.json(copilot.tool_generate_interview_quiz(topic, api_key=api_key, provider=provider))

with tab_tasks:
    st.subheader("Persistent SQLite Study Goals")
    new_t = st.text_input("New Study Goal")
    prio = st.selectbox("Priority", ["High", "Medium", "Low"])
    if st.button("Save Goal") and new_t.strip():
        st.success(f"Saved: {copilot.tool_add_study_task(new_t, prio)}")
    st.table(copilot.tool_list_study_tasks()["tasks"])
