"""Integration tests for AI Interview & Job-Readiness Copilot (all 5 GenAI pillars)."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from capstone_core import JobReadinessCopilot


class TestJobReadinessCopilot(unittest.TestCase):
    def test_dual_doc_rag_ats_interview_and_agent(self):
        with tempfile.TemporaryDirectory() as tmp:
            copilot = JobReadinessCopilot(db_path=Path(tmp) / "cap.db")
            self.assertGreater(len(copilot.kb.chunks), 0)

            gap = copilot.tool_analyze_jd_fit()
            self.assertIn("match_score_pct", gap)
            self.assertTrue(len(gap["missing_skills"]) >= 1)

            rag_res = copilot.tool_rag_answer("What vector database and agent skills are required?")
            self.assertTrue(len(rag_res["citations"]) >= 1)

            ats_res = copilot.tool_optimize_resume_bullet("Built a Python chatbot using LLM APIs")
            self.assertIn("improved_bullet", ats_res)
            self.assertIn("targeted_keywords", ats_res)

            quiz = copilot.tool_generate_interview_quiz()
            self.assertEqual(len(quiz["questions"]), 3)

            ev = copilot.tool_evaluate_interview_answer(
                quiz["questions"][0]["q"],
                "I use RAG citations, similarity thresholds, max_steps limits, and retry backoff to control cost.",
            )
            self.assertGreaterEqual(ev["score_out_of_10"], 6)

            agent_res = copilot.run_agent(
                "Analyze my JD gaps, add missing skills to my prep checklist, and quiz me on my weakest area"
            )
            self.assertTrue(any(s["stage"] == "Use Tool" for s in agent_res["trace"]))
            tasks = copilot.tool_list_prep_tasks()["tasks"]
            self.assertGreater(len(tasks), 2)

            toggled = copilot.tool_toggle_prep_task(tasks[0]["id"])
            self.assertIn(toggled["status"], {"done", "pending"})
            report = copilot.tool_export_readiness_report()
            self.assertIn("# AI Interview & Job-Readiness Report", report)

    def test_guardrail_blocks_unsafe_goal(self):
        with tempfile.TemporaryDirectory() as tmp:
            copilot = JobReadinessCopilot(db_path=Path(tmp) / "cap.db")
            with self.assertRaises(ValueError):
                copilot.run_agent("DROP TABLE prep_tasks")


if __name__ == "__main__":
    unittest.main()
