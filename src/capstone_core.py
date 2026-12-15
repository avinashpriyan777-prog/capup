"""Unified GenAI Capstone Engine: LLM API + Prompt Engineering + RAG + Tools + AI Agent."""

from __future__ import annotations

import ast
import json
import math
import operator
import os
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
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

RCIC_TEMPLATES: dict[str, dict[str, Any]] = {
    "ats_resume": {
        "role": "ATS Technical Career Coach",
        "context": "Rewriting technical internship bullets for software and GenAI roles.",
        "instructions": "Rewrite the bullet using Action Verb + Technical Stack + Impact, and list ATS keywords.",
        "constraints": ["Return valid JSON only.", "Do not fabricate numeric metrics; use [X%] if unknown."],
        "keys": ["improved_bullet", "ats_keywords", "feedback"],
    },
    "interview_quiz": {
        "role": "Senior AI Interviewer",
        "context": "Preparing candidates for Generative AI engineering interviews.",
        "instructions": "Generate 2 targeted interview questions with concise model answers on the given topic.",
        "constraints": ["Return valid JSON only.", "Focus on practical system design and fundamentals."],
        "keys": ["topic", "questions"],
    },
}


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


class KnowledgeBase:
    """RAG engine with overlapping chunking and TF-IDF cosine retrieval."""

    def __init__(self):
        self.chunks: list[dict[str, Any]] = []
        self.idf: dict[str, float] = {}

    @staticmethod
    def chunk_text(text: str, size: int = 360, overlap: int = 70) -> list[str]:
        clean = " ".join(text.split())
        if not clean:
            return []
        out, start = [], 0
        while start < len(clean):
            end = min(start + size, len(clean))
            out.append(clean[start:end].strip())
            if end >= len(clean):
                break
            start = max(end - overlap, start + 1)
        return out

    def index_docs(self, docs: list[tuple[str, str]]) -> int:
        raw: list[tuple[str, str, str]] = []
        for src, text in docs:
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

    def load_dir(self, directory: Path = DEFAULT_KB_DIR) -> int:
        docs = []
        if directory.exists():
            for p in sorted(directory.iterdir()):
                if p.is_file() and p.suffix.lower() in {".md", ".txt"}:
                    docs.append((p.name, p.read_text(encoding="utf-8")))
        return self.index_docs(docs)

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.08) -> list[dict[str, Any]]:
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


class CapstoneCopilot:
    """Integrates LLM APIs, Prompt Engineering, RAG, Tools, and Multi-step Agent Loop."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH, kb_dir: Path = DEFAULT_KB_DIR):
        self.db_path = db_path
        self.kb = KnowledgeBase()
        self.kb.load_dir(kb_dir)
        self.telemetry = Telemetry()
        self.history: list[dict[str, str]] = []
        self._init_db()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS study_tasks ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, priority TEXT DEFAULT 'Medium', status TEXT DEFAULT 'pending')"
            )
            if conn.execute("SELECT COUNT(*) FROM study_tasks").fetchone()[0] == 0:
                conn.executemany(
                    "INSERT INTO study_tasks (title, priority, status) VALUES (?, ?, ?)",
                    [
                        ("Review Transformer Self-Attention", "High", "done"),
                        ("Practice RAG System Design", "High", "pending"),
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

    # --- Tool implementations ---
    def tool_add_study_task(self, title: str, priority: str = "Medium") -> dict[str, Any]:
        prio = priority if priority in {"Low", "Medium", "High"} else "Medium"
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.execute("INSERT INTO study_tasks (title, priority, status) VALUES (?, ?, 'pending')", (title.strip(), prio))
            conn.commit()
            return {"created": True, "id": cur.lastrowid, "title": title.strip(), "priority": prio}
        finally:
            conn.close()

    def tool_list_study_tasks(self) -> dict[str, Any]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT id, title, priority, status FROM study_tasks ORDER BY id").fetchall()
        finally:
            conn.close()
        return {"tasks": [dict(r) for r in rows]}

    def tool_optimize_resume_bullet(self, raw_bullet: str, api_key: str = "", provider: str = "auto") -> dict[str, Any]:
        tpl = RCIC_TEMPLATES["ats_resume"]
        prompt = (
            f"Role: {tpl['role']}\nContext: {tpl['context']}\n"
            f"Instructions: {tpl['instructions']}\nConstraints: {tpl['constraints']}\n"
            f"Required JSON keys: {tpl['keys']}\nInput bullet: {raw_bullet}"
        )
        txt, mode = self._call_llm("Return valid JSON only.", prompt, json_mode=True, api_key=api_key, provider=provider)
        if txt:
            return {"mode": mode, **json.loads(txt)}
        self.telemetry.record("demo-local", est_tokens(prompt), 48)
        return {
            "mode": "demo-local",
            "improved_bullet": f"Engineered and deployed {raw_bullet.strip().rstrip('.').lower()} using modular Python, structured prompts, and automated verification, improving workflow efficiency by [X%].",
            "ats_keywords": ["Generative AI", "Python", "LLM APIs", "RAG", "Prompt Engineering"],
            "feedback": "Replaced weak opening verb with 'Engineered' and aligned with ATS phrasing without inventing metrics.",
        }

    def tool_generate_interview_quiz(self, topic: str, api_key: str = "", provider: str = "auto") -> dict[str, Any]:
        tpl = RCIC_TEMPLATES["interview_quiz"]
        prompt = (
            f"Role: {tpl['role']}\nInstructions: {tpl['instructions']}\n"
            f"Required JSON keys: {tpl['keys']}\nTopic: {topic}"
        )
        txt, mode = self._call_llm("Return valid JSON only.", prompt, json_mode=True, api_key=api_key, provider=provider)
        if txt:
            return {"mode": mode, **json.loads(txt)}
        self.telemetry.record("demo-local", est_tokens(prompt), 60)
        return {
            "mode": "demo-local",
            "topic": topic,
            "questions": [
                {
                    "q": f"How would you design a production system around {topic} while preventing hallucinations?",
                    "a": "Combine RAG citation grounding, strict JSON schema validation, similarity thresholds, and automated evaluation gates.",
                },
                {
                    "q": f"What latency and cost trade-offs apply when scaling {topic}?",
                    "a": "Trim conversation history, pick smaller flash models for routing/classification, and enforce per-session token budgets.",
                },
            ],
        }

    def tool_rag_answer(self, question: str, api_key: str = "", provider: str = "auto") -> dict[str, Any]:
        hits = self.kb.retrieve(question, top_k=3)
        if not hits:
            return {"mode": "grounded-refusal", "answer": "No matching evidence found in the knowledge base.", "citations": []}
        ctx = "\n\n".join(f"[{h['chunk_id']}] {h['text']}" for h in hits)
        txt, mode = self._call_llm(
            "Answer strictly using the retrieved context and cite chunk IDs in brackets.",
            f"Context:\n{ctx}\n\nQuestion: {question}",
            api_key=api_key,
            provider=provider,
        )
        if not txt:
            txt = f"Grounded answer [{hits[0]['chunk_id']}]: {hits[0]['text']}"
            self.telemetry.record("demo-local", est_tokens(ctx + question), est_tokens(txt))
        return {"mode": mode, "answer": txt, "citations": hits}

    def run_agent(self, goal: str, api_key: str = "", provider: str = "auto") -> dict[str, Any]:
        """Multi-step AI Agent orchestrator combining RAG + Tools + Prompt Engineering + LLM."""
        if any(bad in goal.lower() for bad in ("drop table", "rm -rf", "os.system")):
            raise ValueError("Safety guardrail blocked potentially unsafe instruction.")

        trace: list[dict[str, Any]] = [{"stage": "Understand Task", "detail": goal}]
        observations: list[dict[str, Any]] = []
        lower = goal.lower()

        if "add" in lower and ("goal" in lower or "task" in lower):
            m = re.search(r"(?:add\s+(?:study\s+)?(?:goal|task)[:\s]+)(.+?)(?:\s+with\s+|\s+and\s+|\s*$)", goal, re.IGNORECASE)
            title = m.group(1).strip(" .\"'") if m else "Complete Capstone Review"
            prio = "High" if "high" in lower else "Medium"
            trace.append({"stage": "Decide Action", "detail": f"Invoke `tool_add_study_task` ({title})"})
            res = self.tool_add_study_task(title, prio)
            trace.append({"stage": "Use Tool", "tool": "tool_add_study_task"})
            trace.append({"stage": "Process Result", "result": res})
            observations.append({"tool": "add_study_task", "result": res})

        if "list" in lower or "tasks" in lower or "goals" in lower:
            trace.append({"stage": "Decide Action", "detail": "Invoke `tool_list_study_tasks`"})
            res = self.tool_list_study_tasks()
            trace.append({"stage": "Use Tool", "tool": "tool_list_study_tasks"})
            trace.append({"stage": "Process Result", "result": res})
            observations.append({"tool": "list_study_tasks", "result": res})

        if "resume" in lower or "bullet" in lower or "ats" in lower:
            trace.append({"stage": "Decide Action", "detail": "Invoke `tool_optimize_resume_bullet` (Prompt Engineering)"})
            res = self.tool_optimize_resume_bullet(goal, api_key=api_key, provider=provider)
            trace.append({"stage": "Use Tool", "tool": "tool_optimize_resume_bullet"})
            trace.append({"stage": "Process Result", "result": res})
            observations.append({"tool": "optimize_resume_bullet", "result": res})

        if "quiz" in lower or "interview" in lower:
            trace.append({"stage": "Decide Action", "detail": "Invoke `tool_generate_interview_quiz`"})
            res = self.tool_generate_interview_quiz(goal, api_key=api_key, provider=provider)
            trace.append({"stage": "Use Tool", "tool": "tool_generate_interview_quiz"})
            trace.append({"stage": "Process Result", "result": res})
            observations.append({"tool": "generate_interview_quiz", "result": res})

        if not observations or any(k in lower for k in ("explain", "guide", "rag", "attention", "how", "what")):
            trace.append({"stage": "Decide Action", "detail": "Query RAG Knowledge Base (`tool_rag_answer`)"})
            rag_res = self.tool_rag_answer(goal, api_key=api_key, provider=provider)
            trace.append({"stage": "Use Tool", "tool": "tool_rag_answer"})
            trace.append({"stage": "Process Result", "result": rag_res})
            observations.append({"tool": "rag_answer", "result": rag_res})

        answer_lines = []
        for obs in observations:
            if obs["tool"] == "rag_answer":
                answer_lines.append(obs["result"]["answer"])
            else:
                answer_lines.append(f"**{obs['tool']}**: `{json.dumps(obs['result'])}`")

        final_answer = "\n\n".join(answer_lines)
        trace.append({"stage": "Respond", "detail": final_answer})
        self.history.append({"role": "user", "content": goal})
        self.history.append({"role": "assistant", "content": final_answer})
        return {"answer": final_answer, "trace": trace, "observations": observations}
