# Career & Study AI Copilot — GenAI Capstone Project

**Program:** Codomax Generative AI Internship — Module 06 (Capstone)  

## Overview
**Career & Study AI Copilot** is a full-stack Generative AI application that unifies all five core internship pillars—**LLM APIs, Prompt Engineering, RAG, Tool Calling, and AI Agents**—into an interactive assistant for technical interview prep, document-grounded study Q&A, ATS resume optimization, and study task tracking.

## Architecture Diagram
```mermaid
flowchart TD
    UI[Streamlit UI & GitHub Pages Web App] --> Guard[Input Guardrails & Budget Check]
    Guard --> Agent[AI Agent Orchestrator]
    Agent -->|1. Understand & Plan| Prompt[RCIC Prompt Templates & JSON Mode]
    Agent -->|2. Retrieve Evidence| RAG[RAG Pipeline: Chunker + Embeddings + Vector Store]
    Agent -->|3. Execute Actions| Tools[Tools: SQLite Study Tracker, ATS Optimizer, Interview Prep, Calculator]
    Prompt --> LLM[LLM API Adapter: Gemini / OpenAI / Demo Mode]
    RAG --> LLM
    Tools --> Agent
    LLM --> Telemetry[Token Usage, Cost & Trace Logger]
    Telemetry --> UI
```

## Five-Pillar Integration
1. **LLM APIs & Cost Control:** Multi-provider adapter (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or Demo Mode) with environment-variable auth, exponential-backoff retries, token counting, and a session USD budget cap.
2. **Prompt Engineering:** Structured Role-Context-Instructions-Constraints (RCIC) templates and strict JSON output parsing for ATS resume bullets and mock interview questions.
3. **RAG (Retrieval-Augmented Generation):** Document ingestion, overlapping chunking, cosine-similarity vector indexing, and source-cited Q&A over uploaded study notes or career guides.
4. **Tools & Persistent Database:** SQLite study/application task tracker, ATS bullet optimizer, interview question generator, and AST-safe calculator.
5. **AI Agent Loop:** Multi-step planner (`Understand Task -> Decide Action -> Use Tool -> Process Result -> Respond`) with live execution trace.

## Project Structure
```text
module-06-genai-capstone/
├── README.md
├── ARCHITECTURE.md
├── DEMO_SCRIPT.md
├── requirements.txt
├── .env.example
├── knowledge_base/
│   └── study_and_career_guide.md
├── src/
│   └── capstone_core.py
├── app.py
├── docs/
│   └── index.html
├── tests/
│   └── test_capstone.py
└── linkedin-post.txt
```

## Run Locally
```bash
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
python -m unittest discover -s tests
```

## Live Website Deployment (GitHub Pages)
1. Push `module-06-genai-capstone/` to a public GitHub repository.
2. Go to **Settings -> Pages -> Build and deployment -> Deploy from a branch**.
3. Choose `main` and folder **`/docs`**, then click **Save**.
4. Share `https://<your-username>.github.io/<repo-name>/` as your **Live Website** deliverable.
