# System Architecture — CapUp (AI Interview & Job-Readiness Copilot)

## Request & Data Flow
```mermaid
sequenceDiagram
    participant U as Candidate (Web / Streamlit)
    participant A as AI Agent Orchestrator
    participant R as Dual-Doc RAG (Resume + JD)
    participant T as Career Tools & SQLite DB
    participant L as LLM API (Gemini / OpenAI)

    U->>A: Submit Resume + JD + Prep Goal
    A->>A: Safety guardrail check
    A->>R: Index Resume & JD -> Compute Match & Retrieve Top-K
    R-->>A: Matched/Missing Skills + Cited Chunks
    A->>T: Auto-create missing-skill tasks in SQLite / localStorage
    T-->>A: Updated Prep Checklist
    A->>L: RCIC JSON Prompt (ATS Tailor / Mock Interview Rubric)
    L-->>A: Structured JSON + Token Telemetry
    A-->>U: Match Score + Citations + Quiz + Agent Step Trace
```

## Key Design Decisions
- **Dual-Doc RAG Grounding:** Indexing both `resume` and `job_description` in a shared vector space lets Q&A surface evidence from both sides with similarity bars and explicit hallucination-guard refusal.
- **Honest ATS Prompting:** Constraints explicitly forbid fabricating metrics, inserting `[X%]` placeholders when candidate numbers are missing.
- **Zero-Backend Live Demo:** `docs/index.html` mirrors the Python core in browser-native JS with `localStorage` persistence so recruiters can test every workflow on GitHub Pages without spinning up a server.
