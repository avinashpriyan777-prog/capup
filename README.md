# AI Interview & Job-Readiness Copilot — GenAI Capstone Project

**Program:** Codomax Generative AI Internship — Module 06 (Capstone)  
**Live Website:** https://avinashpriyan777-prog.github.io/codomax-genai-capstone/  

## Problem & Purpose
Candidates applying for technical roles struggle to turn a generic resume and a target job description (JD) into a concrete preparation plan. **AI Interview & Job-Readiness Copilot** solves that end-to-end in one workspace by analyzing resume-to-JD skill gaps, rewriting weak bullets for ATS alignment, simulating gap-targeted mock interviews with rubric scoring, and building a persistent interview prep checklist.

## Architecture Diagram
```mermaid
flowchart TD
    UI[Streamlit App & GitHub Pages Web UI] --> Guard[Input Guardrails & Budget Telemetry]
    Guard --> Agent[Multi-Step AI Agent Orchestrator]
    Agent -->|1. Analyze Gap & Retrieve| RAG[Dual-Doc RAG: Resume + Target JD Chunker & Cosine Store]
    Agent -->|2. Rewrite & Score| Prompt[RCIC Prompt Templates & Strict JSON Mode]
    Agent -->|3. Persist & Export| Tools[SQLite / localStorage Prep Checklist & Report Exporter]
    Prompt --> LLM[LLM API Adapter: Gemini / OpenAI / Demo Mode]
    RAG --> LLM
    Tools --> Agent
    LLM --> UI
```

## Five-Pillar Integration
1. **LLM APIs & Telemetry:** Supports Google Gemini, OpenAI, and instant Demo Mode with environment-variable auth and token/USD cost tracking.
2. **Prompt Engineering (JSON):** Enforces structured JSON schemas for JD-tailored ATS bullet rewrites and candidate answer evaluation rubrics.
3. **Dual-Doc RAG:** Indexes both Resume and Target JD into overlapping chunks, computes cosine similarity, and answers gap questions with inline chunk citations (`[resume#c0]`, `[job_description#c1]`).
4. **Tools & Persistent State:** JD Match & Skill Gap Analyzer, Mock Interview Answer Evaluator, SQLite/`localStorage` Prep Checklist (`add`, `toggle`), and Markdown Readiness Report export.
5. **AI Agent Loop:** Autonomous multi-step planner (`Understand Task -> Decide Action -> Use Tool -> Process Result -> Respond`) with safety guardrails.

## Quick Start
```bash
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
python -m unittest discover -s tests -v
```
