# System Architecture — Career & Study AI Copilot

## Data & Control Flow
```mermaid
sequenceDiagram
    participant U as User (Web / Streamlit UI)
    participant A as Agent Orchestrator
    participant R as RAG Vector Store
    participant T as Tool Registry & SQLite DB
    participant L as LLM API (Gemini / OpenAI)

    U->>A: Submit goal or question
    A->>A: Safety & budget check
    alt Document knowledge needed
        A->>R: Embed query & retrieve Top-K chunks
        R-->>A: Grounded chunks + citation IDs
    end
    alt Action or structured workflow needed
        A->>T: Invoke allowlisted tool (SQLite / ATS / Quiz / Math)
        T-->>A: Structured JSON tool result
    end
    A->>L: RCIC Prompt + Context + Tool Observations
    L-->>A: Grounded response + token usage
    A-->>U: Final answer + citations + agent step trace + cost
```

## Component Responsibilities
- **Safety & Cost Layer:** Enforces input blocklists, `max_steps=5` loop caps, and session USD budget limits.
- **RAG Engine (`KnowledgeBase`):** Splits study notes/resumes into 360-char overlapping chunks, indexes them via Gemini/OpenAI embeddings or TF-IDF fallback, and guards against hallucinations using a minimum similarity threshold.
- **Prompt Templates (`RCIC_TEMPLATES`):** Enforces JSON schema outputs for ATS bullet rewriting and interview Q&A generation.
- **Agent State & Memory:** Persists study goals in `capstone_state.db` (`study_tasks` and `agent_logs` tables).
