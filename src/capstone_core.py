"""AI Interview & Job-Readiness Copilot Engine (LLM API + Prompt Engineering + Dual-Doc RAG + Tools + AI Agent)."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


TOKEN_RE = re.compile(r"[a-z0-9]+")
DEFAULT_KB_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"
DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "capstone_state.db"

MODEL_PRICING: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gpt-4o-mini": (0.15, 0.60),
    "demo-local": (0.0, 0.0),
}

TRACKED_SKILLS = [
    "python", "llm", "gemini", "openai", "rag", "embeddings", "vector",
    "chunking", "prompt engineering", "json", "evaluation", "agents",
    "tool calling", "sql", "sqlite", "streamlit", "rest apis", "git",
    "unit tests", "error handling", "cost control", "guardrails",
]


def est_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


@dataclass
class Telemetry:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0

    def record(self, model: str, in_tok: int, out_tok: int) -> float:
        in_r, out_r = MODEL_PRICING.get(model, (0.2, 0.8))
        c = (in_tok / 1_000_000) * in_r + (out_tok / 1_000_000) * out_r
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        self.cost_usd += c
        self.calls += 1
        return c


class DualDocKnowledgeBase:
    """RAG engine indexing Resume, Target Job Description, and optional extra notes."""

    def __init__(self):
        self.chunks: list[dict[str, Any]] = []
        self.idf: dict[str, float] = {}
        self.resume_text: str = ""
        self.jd_text: str = ""

    @staticmethod
    def chunk_text(text: str, size: int = 340, overlap: int = 65) -> list[str]:
        clean = " ".join(text.split())
        if not clean:
            return []
        out, start = [], 0
        while start < len(clean):
            end = min(start + size, len(clean))
            if end < len(clean):
                sp = clean.rfind(" ", start, end)
                if sp > start + (size // 2):
                    end = sp
            out.append(clean[start:end].strip())
            if end >= len(clean):
                break
            start = max(end - overlap, start + 1)
        return [c for c in out if c]

    def index_docs(self, docs: list[tuple[str, str]]) -> int:
        raw: list[tuple[str, str, str]] = []
        for src, text in docs:
            if src == "resume":
                self.resume_text = text
            elif src == "job_description":
                self.jd_text = text
            for idx, piece in enumerate(self.chunk_text(text)):
                raw.append((f"{src}#c{idx}", src, piece))

        if not raw:
            self.chunks = []
            return 0

        tokenized = [TOKEN_RE.findall(c[2].lower()) for c in raw]
        n = len(tokenized)
        df: Counter[str] = Counter()
        for toks in tokenized:
            df.update(set(toks))
        self.idf = {w: math.log((1 + n) / (1 + f)) + 1.0 for w, f in df.items()}

        self.chunks = []
        for (cid, src, txt), toks in zip(raw, tokenized):
            tf = Counter(toks)
            tot = max(1, len(toks))
            vec = {w: (cnt / tot) * self.idf[w] for w, cnt in tf.items()}
            self.chunks.append({"chunk_id": cid, "source": src, "text": txt, "vec": vec})
        return len(self.chunks)

    def load_default_dir(self, directory: Path = DEFAULT_KB_DIR) -> int:
        docs: list[tuple[str, str]] = []
        resume_p = directory / "sample_resume.md"
        jd_p = directory / "sample_job_description.md"
        if resume_p.exists():
            docs.append(("resume", resume_p.read_text(encoding="utf-8")))
        if jd_p.exists():
            docs.append(("job_description", jd_p.read_text(encoding="utf-8")))
        return self.index_docs(docs)

    def retrieve(self, query: str, top_k: int = 4, min_score: float = 0.08) -> list[dict[str, Any]]:
        toks = TOKEN_RE.findall(query.lower())
        if not toks or not self.chunks:
            return []
        tf = Counter(toks)
        tot = len(toks)
        q_vec = {w: (cnt / tot) * self.idf.get(w, 1.0) for w, cnt in tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0:
            return []

        scored = []
        for c in self.chunks:
            c_vec = c["vec"]
            dot = sum(v * c_vec.get(k, 0.0) for k, v in q_vec.items())
            c_norm = math.sqrt(sum(v * v for v in c_vec.values()))
            score = dot / (q_norm * c_norm) if c_norm else 0.0
            if score >= min_score:
                scored.append({
                    "chunk_id": c["chunk_id"],
                    "source": c["source"],
                    "score": round(score, 4),
                    "text": c["text"],
                })
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]


class JobReadinessCopilot:
    """AI Interview & Job-Readiness Copilot integrating LLM APIs, Prompts, RAG, Tools & Agent."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH, kb_dir: Path = DEFAULT_KB_DIR):
        self.db_path = db_path
        self.kb = DualDocKnowledgeBase()
        self.kb.load_default_dir(kb_dir)
        self.telemetry = Telemetry()
        self.history: list[dict[str, str]] = []
        self._init_db()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS prep_tasks ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "title TEXT NOT NULL, "
                "category TEXT NOT NULL DEFAULT 'Technical', "
                "priority TEXT NOT NULL DEFAULT 'Medium', "
                "status TEXT NOT NULL DEFAULT 'pending')"
            )
            if conn.execute("SELECT COUNT(*) FROM prep_tasks").fetchone()[0] == 0:
                conn.executemany(
                    "INSERT INTO prep_tasks (title, category, priority, status) VALUES (?, ?, ?, ?)",
                    [
                        ("Prepare 2-minute RAG architecture walkthrough", "System Design", "High", "pending"),
                        ("Quantify GenAI project bullets for ATS", "Resume", "High", "done"),
                    ],
                )
            conn.commit()
        finally:
            conn.close()

    def _call_llm(self, system_prompt: str, user_prompt: str, json_mode: bool = False, api_key: str = "", provider: str = "auto") -> tuple[str, str]:
        g_key = api_key.strip() if provider == "gemini" else os.getenv("GEMINI_API_KEY", "").strip()
        o_key = api_key.strip() if provider == "openai" else os.getenv("OPENAI_API_KEY", "").strip()

        if (provider in {"auto", "gemini"}) and g_key:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=g_key)
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.25,
                    response_mime_type="application/json" if json_mode else "text/plain",
                ),
            )
            txt = resp.text or ""
            self.telemetry.record("gemini-2.5-flash", est_tokens(system_prompt + user_prompt), est_tokens(txt))
            return txt, "live-gemini"

        if (provider in {"auto", "openai"}) and o_key:
            from openai import OpenAI
            client = OpenAI(api_key=o_key)
            kwargs: dict[str, Any] = {
                "model": "gpt-4o-mini",
                "temperature": 0.25,
                "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
            txt = resp.choices[0].message.content or ""
            self.telemetry.record("gpt-4o-mini", est_tokens(system_prompt + user_prompt), est_tokens(txt))
            return txt, "live-openai"

        return "", "demo-local"

    # --- Tool 1: Dual-Doc JD Match & Skill Gap Analyzer ---
    def tool_analyze_jd_fit(self) -> dict[str, Any]:
        jd_lower = self.kb.jd_text.lower()
        res_lower = self.kb.resume_text.lower()
        required = [s for s in TRACKED_SKILLS if s in jd_lower]
        if not required:
            required = ["python", "rag", "prompt engineering", "agents", "unit tests"]
        matched = [s for s in required if s in res_lower]
        missing = [s for s in required if s not in res_lower]
        score = round((len(matched) / max(1, len(required))) * 100)
        return {
            "match_score_pct": score,
            "required_skills": required,
            "matched_skills": matched,
            "missing_skills": missing,
        }

    # --- Tool 2: Grounded RAG Q&A over Resume + JD ---
    def tool_rag_answer(self, question: str, api_key: str = "", provider: str = "auto") -> dict[str, Any]:
        hits = self.kb.retrieve(question, top_k=4)
        if not hits:
            return {
                "mode": "grounded-refusal",
                "answer": "No matching evidence found in your uploaded Resume or Target Job Description.",
                "citations": [],
            }
        ctx = "\n\n".join(f"[{h['chunk_id']} | score={h['score']}] {h['text']}" for h in hits)
        txt, mode = self._call_llm(
            "You are an AI Interview & Job-Readiness Coach. Answer using ONLY the Resume and JD context, citing chunk IDs in brackets.",
            f"Context:\n{ctx}\n\nQuestion: {question}",
            api_key=api_key,
            provider=provider,
        )
        if not txt:
            gap = self.tool_analyze_jd_fit()
            txt = (
                f"Based on your documents ({', '.join('[' + h['chunk_id'] + ']' for h in hits[:2])}): "
                f"{hits[0]['text']}\n\n"
                f"Current JD Match: **{gap['match_score_pct']}%** · Missing keywords to highlight/study: "
                f"`{', '.join(gap['missing_skills']) or 'None'}`."
            )
            self.telemetry.record("demo-local", est_tokens(ctx + question), est_tokens(txt))
        return {"mode": mode, "answer": txt, "citations": hits}

    # --- Tool 3: JD-Tailored ATS Resume Bullet Optimizer (JSON) ---
    def tool_optimize_resume_bullet(self, raw_bullet: str, api_key: str = "", provider: str = "auto") -> dict[str, Any]:
        gap = self.tool_analyze_jd_fit()
        target_kws = (gap["missing_skills"] + gap["matched_skills"])[:6]
        prompt = (
            "Role: ATS Technical Recruiter\n"
            f"Context: Tailoring a candidate's bullet to a target JD emphasizing keywords: {target_kws}\n"
            "Instructions: Rewrite using Action Verb + Technical Stack + Measurable Impact.\n"
            "Constraints: Return valid JSON only with keys [improved_bullet, targeted_keywords, rationale]. Never invent metrics; use [X%] placeholders.\n"
            f"Raw Bullet: {raw_bullet}"
        )
        txt, mode = self._call_llm("Return valid JSON only.", prompt, json_mode=True, api_key=api_key, provider=provider)
        if txt:
            return {"mode": mode, **json.loads(txt)}
        self.telemetry.record("demo-local", est_tokens(prompt), 55)
        focus_kw = ", ".join(target_kws[:3]) if target_kws else "RAG, LLM APIs, JSON validation"
        return {
            "mode": "demo-local",
            "improved_bullet": (
                f"Engineered and deployed {raw_bullet.strip().rstrip('.').lower()} integrating {focus_kw}, "
                "automated error handling, and unit-tested workflows, reducing manual effort by [X%]."
            ),
            "targeted_keywords": target_kws,
            "rationale": "Started with a high-ownership action verb, injected missing JD terminology, and avoided fabricated metrics.",
        }

    # --- Tool 4: Tailored Mock Interview Generator & Answer Evaluator ---
    def tool_generate_interview_quiz(self, topic: str = "", api_key: str = "", provider: str = "auto") -> dict[str, Any]:
        gap = self.tool_analyze_jd_fit()
        focus = topic.strip() or (", ".join(gap["missing_skills"][:2]) or "RAG & AI Agents")
        prompt = (
            "Role: Senior GenAI Hiring Manager\n"
            f"Instructions: Generate 3 interview questions targeting '{focus}' with strong model answers and evaluation rubrics.\n"
            "Constraints: Return valid JSON with keys [focus_topic, questions] where each item has q, model_answer, rubric."
        )
        txt, mode = self._call_llm("Return valid JSON only.", prompt, json_mode=True, api_key=api_key, provider=provider)
        if txt:
            return {"mode": mode, **json.loads(txt)}
        self.telemetry.record("demo-local", est_tokens(prompt), 85)
        return {
            "mode": "demo-local",
            "focus_topic": focus,
            "questions": [
                {
                    "q": f"How would you design a production {focus} workflow with error handling and cost control?",
                    "model_answer": "Decouple retrieval/tool layers, enforce strict JSON schemas, add exponential-backoff retries, track per-turn tokens, and cap session spend.",
                    "rubric": "Mentions schema validation, retries, token/cost limits, and separation of concerns.",
                },
                {
                    "q": "How do you prevent hallucinations in a RAG pipeline when the document lacks an answer?",
                    "model_answer": "Apply similarity score thresholds, cite exact chunk IDs, and instruct the model to refuse rather than extrapolate when retrieved score is low.",
                    "rubric": "Mentions similarity thresholding, grounded citations, and explicit refusal.",
                },
                {
                    "q": "What guardrails make an AI Agent safe compared to an unconstrained loop?",
                    "model_answer": "Use a strict tool allowlist, typed arguments, max_steps loop cap, and input/SQL injection filtering.",
                    "rubric": "Mentions allowlists, step budgets, and input sanitization.",
                },
            ],
        }

    def tool_evaluate_interview_answer(self, question: str, candidate_answer: str, api_key: str = "", provider: str = "auto") -> dict[str, Any]:
        if not candidate_answer.strip():
            raise ValueError("Please enter your practice answer before evaluating.")
        prompt = (
            "Role: Technical Interviewer\n"
            "Evaluate the candidate's answer on clarity, technical depth, and production awareness.\n"
            "Return valid JSON only with keys: [score_out_of_10, strengths, missing_points, improved_tip].\n"
            f"Question: {question}\nCandidate Answer: {candidate_answer}"
        )
        txt, mode = self._call_llm("Return valid JSON only.", prompt, json_mode=True, api_key=api_key, provider=provider)
        if txt:
            return {"mode": mode, **json.loads(txt)}
        self.telemetry.record("demo-local", est_tokens(prompt), 50)
        words = len(candidate_answer.split())
        key_hits = sum(1 for kw in ("rag", "token", "json", "retry", "citation", "guardrail", "limit", "cost", "vector", "agent") if kw in candidate_answer.lower())
        score = min(10, max(4, 4 + (2 if words >= 18 else 0) + min(4, key_hits)))
        return {
            "mode": "demo-local",
            "score_out_of_10": score,
            "strengths": "Clear structure and direct attempt at the engineering trade-offs." if words >= 12 else "Concise opening statement.",
            "missing_points": "Include concrete mechanisms (e.g., similarity thresholds, max_steps caps, retry backoff, or token budgets)." if key_hits < 3 else "Strong technical coverage!",
            "improved_tip": "Use the STAR or Problem -> Architecture -> Guardrail -> Metric structure for senior-level clarity.",
        }

    # --- Tool 5: SQLite Prep Checklist & Markdown Report ---
    def tool_add_prep_task(self, title: str, category: str = "Technical", priority: str = "Medium") -> dict[str, Any]:
        prio = priority if priority in {"Low", "Medium", "High"} else "Medium"
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.execute(
                "INSERT INTO prep_tasks (title, category, priority, status) VALUES (?, ?, ?, 'pending')",
                (title.strip(), category.strip() or "Technical", prio),
            )
            conn.commit()
            return {"created": True, "id": cur.lastrowid, "title": title.strip(), "category": category, "priority": prio}
        finally:
            conn.close()

    def tool_list_prep_tasks(self) -> dict[str, Any]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT id, title, category, priority, status FROM prep_tasks ORDER BY id").fetchall()
        finally:
            conn.close()
        return {"tasks": [dict(r) for r in rows]}

    def tool_toggle_prep_task(self, task_id: int) -> dict[str, Any]:
        conn = sqlite3.connect(self.db_path)
        try:
            row = conn.execute("SELECT status FROM prep_tasks WHERE id = ?", (task_id,)).fetchone()
            if not row:
                raise ValueError(f"Task ID {task_id} not found.")
            new_status = "done" if row[0] != "done" else "pending"
            conn.execute("UPDATE prep_tasks SET status = ? WHERE id = ?", (new_status, task_id))
            conn.commit()
            return {"id": task_id, "status": new_status}
        finally:
            conn.close()

    def tool_export_readiness_report(self) -> str:
        gap = self.tool_analyze_jd_fit()
        tasks = self.tool_list_prep_tasks()["tasks"]
        lines = [
            "# AI Interview & Job-Readiness Report",
            f"- **JD Match Score:** {gap['match_score_pct']}%",
            f"- **Matched Skills:** {', '.join(gap['matched_skills']) or 'None'}",
            f"- **Missing Skill Gaps:** {', '.join(gap['missing_skills']) or 'None'}",
            "\n## Interview Prep Checklist",
        ]
        for t in tasks:
            mark = "x" if t["status"] == "done" else " "
            lines.append(f"- [{mark}] **{t['title']}** ({t['category']} · {t['priority']})")
        return "\n".join(lines)

    # --- Multi-Step AI Agent Orchestrator ---
    def run_agent(self, goal: str, api_key: str = "", provider: str = "auto") -> dict[str, Any]:
        if any(bad in goal.lower() for bad in ("drop table", "rm -rf", "os.system")):
            raise ValueError("Safety guardrail blocked potentially unsafe instruction.")

        trace: list[dict[str, Any]] = [{"stage": "Understand Task", "detail": goal}]
        observations: list[dict[str, Any]] = []
        lower = goal.lower()

        if any(k in lower for k in ("gap", "match", "fit", "missing", "analyze", "plan")):
            trace.append({"stage": "Decide Action", "detail": "Run Dual-Doc JD Match & Skill Gap Analyzer (`tool_analyze_jd_fit`)"})
            gap = self.tool_analyze_jd_fit()
            trace.append({"stage": "Use Tool", "tool": "tool_analyze_jd_fit"})
            trace.append({"stage": "Process Result", "result": gap})
            observations.append({"tool": "analyze_jd_fit", "result": gap})

            if any(k in lower for k in ("add", "plan", "checklist", "tasks")) and gap["missing_skills"]:
                for skill in gap["missing_skills"][:2]:
                    t_title = f"Review & build demo note for missing JD skill: {skill}"
                    trace.append({"stage": "Decide Action", "detail": f"Auto-create prep task for '{skill}'"})
                    added = self.tool_add_prep_task(t_title, category="Skill Gap", priority="High")
                    trace.append({"stage": "Use Tool", "tool": "tool_add_prep_task"})
                    trace.append({"stage": "Process Result", "result": added})
                    observations.append({"tool": "add_prep_task", "result": added})

        if "add" in lower and ("task" in lower or "goal" in lower) and not any(o["tool"] == "add_prep_task" for o in observations):
            m = re.search(r"(?:add\s+(?:prep\s+|study\s+)?(?:goal|task)[:\s]+)(.+?)(?:\s+with\s+|\s+and\s+|\s*$)", goal, re.IGNORECASE)
            title = m.group(1).strip(" .\"'") if m else "Practice GenAI System Design"
            prio = "High" if "high" in lower else "Medium"
            trace.append({"stage": "Decide Action", "detail": f"Create prep task `{title}`"})
            added = self.tool_add_prep_task(title, category="Interview Prep", priority=prio)
            trace.append({"stage": "Use Tool", "tool": "tool_add_prep_task"})
            trace.append({"stage": "Process Result", "result": added})
            observations.append({"tool": "add_prep_task", "result": added})

        if any(k in lower for k in ("resume", "bullet", "ats")):
            trace.append({"stage": "Decide Action", "detail": "Invoke ATS Resume Bullet Optimizer (Prompt Engineering)"})
            ats = self.tool_optimize_resume_bullet(goal, api_key=api_key, provider=provider)
            trace.append({"stage": "Use Tool", "tool": "tool_optimize_resume_bullet"})
            trace.append({"stage": "Process Result", "result": ats})
            observations.append({"tool": "optimize_resume_bullet", "result": ats})

        if any(k in lower for k in ("quiz", "interview", "question", "weakest")):
            trace.append({"stage": "Decide Action", "detail": "Generate gap-targeted Mock Interview Questions"})
            quiz = self.tool_generate_interview_quiz("", api_key=api_key, provider=provider)
            trace.append({"stage": "Use Tool", "tool": "tool_generate_interview_quiz"})
            trace.append({"stage": "Process Result", "result": quiz})
            observations.append({"tool": "generate_interview_quiz", "result": quiz})

        if not observations or any(k in lower for k in ("explain", "where", "how", "what", "why")):
            trace.append({"stage": "Decide Action", "detail": "Query Dual-Doc RAG Knowledge Base (`tool_rag_answer`)"})
            rag = self.tool_rag_answer(goal, api_key=api_key, provider=provider)
            trace.append({"stage": "Use Tool", "tool": "tool_rag_answer"})
            trace.append({"stage": "Process Result", "result": rag})
            observations.append({"tool": "rag_answer", "result": rag})

        summary = []
        for obs in observations:
            if obs["tool"] == "rag_answer":
                summary.append(obs["result"]["answer"])
            else:
                summary.append(f"**{obs['tool']}**: `{json.dumps(obs['result'])}`")

        final_answer = "\n\n".join(summary)
        trace.append({"stage": "Respond", "detail": final_answer})
        self.history.append({"role": "user", "content": goal})
        self.history.append({"role": "assistant", "content": final_answer})
        return {"answer": final_answer, "trace": trace, "observations": observations}


# Backward-compatible alias
CapstoneCopilot = JobReadinessCopilot
