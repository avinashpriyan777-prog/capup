"""Streamlit UI for AI Interview & Job-Readiness Copilot (Codomax GenAI Capstone)."""

from __future__ import annotations

import sys
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from capstone_core import JobReadinessCopilot

st.set_page_config(page_title="CapUp — AI Interview & Job-Readiness Copilot", page_icon="🎯", layout="wide")

if "copilot" not in st.session_state:
    st.session_state.copilot = JobReadinessCopilot()
if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = None

copilot: JobReadinessCopilot = st.session_state.copilot


def _read_uploaded_text(uploaded_file) -> str:
    if uploaded_file.name.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader
            reader = PdfReader(uploaded_file)
            return "\n".join(p.extract_text() or "" for p in reader.pages)
        except Exception:
            return ""
    return uploaded_file.read().decode("utf-8", errors="ignore")


with st.sidebar:
    st.title("🎯 Candidate Workspace")
    provider = st.selectbox("LLM Provider", ["auto", "gemini", "openai"], index=0)
    api_key = st.text_input("Optional API Key", type="password", placeholder="Uses Demo Mode if blank")

    st.subheader("1. Resume & Target JD")
    res_file = st.file_uploader("Upload Resume (.txt/.md/.pdf)", type=["txt", "md", "pdf"])
    jd_file = st.file_uploader("Upload Target JD (.txt/.md/.pdf)", type=["txt", "md", "pdf"])

    resume_txt = st.text_area("Resume Text", value=copilot.kb.resume_text, height=130)
    jd_txt = st.text_area("Target Job Description", value=copilot.kb.jd_text, height=130)

    if res_file is not None:
        extracted = _read_uploaded_text(res_file)
        if extracted:
            resume_txt = extracted
    if jd_file is not None:
        extracted = _read_uploaded_text(jd_file)
        if extracted:
            jd_txt = extracted

    if st.button("Index & Analyze Fit", type="primary", use_container_width=True):
        n = copilot.kb.index_docs([("resume", resume_txt), ("job_description", jd_txt)])
        st.success(f"Indexed {n} chunks across Resume & JD!")

    st.divider()
    st.subheader("📊 Telemetry")
    t = copilot.telemetry
    c1, c2 = st.columns(2)
    c1.metric("In Tokens", t.input_tokens)
    c2.metric("Out Tokens", t.output_tokens)
    st.metric("Est. Cost (USD)", f"${t.cost_usd:.5f}")
    st.caption(f"Indexed RAG Chunks: {len(copilot.kb.chunks)}")

st.title("🎯 CapUp — AI Interview & Job-Readiness Copilot")
st.caption("Resume + Target Job Description → Gap Analysis (RAG) → ATS Bullet Tailor (Prompt JSON) → Mock Interview → Agent Prep Plan")

tab_fit, tab_ats, tab_interview, tab_agent, tab_tasks = st.tabs(
    ["📊 JD Match & RAG Q&A", "✍️ ATS Bullet Tailor", "🎤 Mock Interview Coach", "🤖 AI Agent Planner", "✅ Prep Checklist & Report"]
)

with tab_fit:
    gap = copilot.tool_analyze_jd_fit()
    st.metric("Target JD Match Score", f"{gap['match_score_pct']}%")
    st.progress(gap["match_score_pct"] / 100)
    col_m, col_g = st.columns(2)
    col_m.success(f"**Matched Skills:** {', '.join(gap['matched_skills']) or 'None'}")
    col_g.warning(f"**Missing Skill Gaps:** {', '.join(gap['missing_skills']) or 'None'}")

    st.subheader("Ask Grounded Questions Across Resume & JD")
    q = st.text_input("Question", value="Where does my resume align or lack experience for this JD?")
    if st.button("Run Dual-Doc RAG Q&A") and q.strip():
        res = copilot.tool_rag_answer(q, api_key=api_key, provider=provider)
        st.markdown(res["answer"])
        for cit in res["citations"]:
            st.caption(f"Source `{cit['chunk_id']}` · similarity `{cit['score']}` — {cit['text']}")

with tab_ats:
    st.subheader("JD-Targeted ATS Resume Bullet Optimizer")
    raw_b = st.text_area("Paste a weak resume bullet:", value="Built a python chatbot using LLM APIs.")
    if st.button("Tailor Bullet to Target JD"):
        out = copilot.tool_optimize_resume_bullet(raw_b, api_key=api_key, provider=provider)
        st.success(out["improved_bullet"])
        st.json(out)

with tab_interview:
    st.subheader("Gap-Targeted Mock Interview Simulator")
    topic = st.text_input("Optional Focus Topic (leave blank to auto-target JD skill gaps)", value="")
    if st.button("Generate Tailored Interview Questions"):
        st.session_state.quiz_data = copilot.tool_generate_interview_quiz(topic, api_key=api_key, provider=provider)

    if st.session_state.quiz_data:
        qd = st.session_state.quiz_data
        st.info(f"Focus Area: **{qd['focus_topic']}**")
        for idx, item in enumerate(qd["questions"], start=1):
            st.markdown(f"**Q{idx}. {item['q']}**")
            with st.expander(f"Reveal Model Answer & Rubric (Q{idx})"):
                st.write(item["model_answer"])
                st.caption(f"Rubric: {item['rubric']}")
        sel_q = st.selectbox("Pick a question to practice:", [q_item["q"] for q_item in qd["questions"]])
        cand_ans = st.text_area("Your practice answer:", height=100)
        if st.button("Evaluate My Answer"):
            try:
                ev = copilot.tool_evaluate_interview_answer(sel_q, cand_ans, api_key=api_key, provider=provider)
                st.metric("Score", f"{ev['score_out_of_10']} / 10")
                st.json(ev)
            except ValueError as err:
                st.error(str(err))

with tab_agent:
    st.subheader("Multi-Step AI Agent Prep Planner")
    goal = st.text_input(
        "Agent Goal",
        value="Analyze my JD gaps, add missing skills to my prep checklist, and quiz me on my weakest area",
    )
    if st.button("Execute Agent Workflow", type="primary") and goal.strip():
        try:
            out = copilot.run_agent(goal, api_key=api_key, provider=provider)
            st.markdown(out["answer"])
            with st.expander("Agent Execution Trace (Understand → Decide → Tool → Process → Respond)", expanded=True):
                for step in out["trace"]:
                    st.json(step)
        except ValueError as err:
            st.error(str(err))

with tab_tasks:
    st.subheader("Persistent Interview Prep Checklist (SQLite)")
    c_in, c_cat, c_prio = st.columns([3, 1, 1])
    new_t = c_in.text_input("New Prep Task")
    cat = c_cat.selectbox("Category", ["Skill Gap", "System Design", "Resume", "Coding"])
    prio = c_prio.selectbox("Priority", ["High", "Medium", "Low"])
    if st.button("Add Task") and new_t.strip():
        copilot.tool_add_prep_task(new_t, cat, prio)
        st.rerun()

    tasks = copilot.tool_list_prep_tasks()["tasks"]
    for t_item in tasks:
        col1, col2 = st.columns([5, 1])
        badge = "✅" if t_item["status"] == "done" else "⬜"
        col1.write(f"{badge} **{t_item['title']}** · `{t_item['category']}` · `{t_item['priority']}`")
        if col2.button("Toggle", key=f"tgl_{t_item['id']}"):
            copilot.tool_toggle_prep_task(t_item["id"])
            st.rerun()

    st.download_button(
        "Download Readiness Report (.md)",
        data=copilot.tool_export_readiness_report(),
        file_name="interview_readiness_report.md",
        mime="text/markdown",
    )
