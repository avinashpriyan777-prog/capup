"""Integration tests for Module 06 GenAI Capstone (LLM + Prompts + RAG + Tools + Agent)."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from capstone_core import CapstoneCopilot


class TestCapstoneIntegration(unittest.TestCase):
    def test_all_five_pillars(self):
        with tempfile.TemporaryDirectory() as tmp:
            copilot = CapstoneCopilot(db_path=Path(tmp) / "cap.db")
            self.assertGreater(len(copilot.kb.chunks), 0)

            rag_res = copilot.tool_rag_answer("How does ATS resume optimization work?")
            self.assertTrue(len(rag_res["citations"]) >= 1)

            ats_res = copilot.tool_optimize_resume_bullet("Built a RAG assistant in Python")
            self.assertIn("improved_bullet", ats_res)
            self.assertIn("ats_keywords", ats_res)

            agent_res = copilot.run_agent(
                "Add study goal: Practice RAG system design with High priority and quiz me on Transformers"
            )
            self.assertTrue(any(s["stage"] == "Use Tool" for s in agent_res["trace"]))
            self.assertGreater(copilot.telemetry.calls, 0)

    def test_guardrail(self):
        with tempfile.TemporaryDirectory() as tmp:
            copilot = CapstoneCopilot(db_path=Path(tmp) / "cap.db")
            with self.assertRaises(ValueError):
                copilot.run_agent("DROP TABLE study_tasks")


if __name__ == "__main__":
    unittest.main()
