# Study & Career Preparation Guide

## Generative AI System Design Checklist
- Always decouple prompt templates, retrieval pipelines, and LLM provider clients for testability.
- Mitigate hallucinations in production Q&A systems using Retrieval-Augmented Generation (RAG) with source citations and similarity thresholds.
- Bound AI agent execution with tool allowlists, input validation, and maximum step limits (`max_steps`).
- Track prompt and completion tokens per turn to manage API latency and cost budgets.

## ATS Resume Optimization Rules
- Start every experience bullet with a strong action verb (Engineered, Architected, Automated, Evaluated).
- Follow the formula: Action Verb + Technical Implementation + Measurable Impact.
- Include relevant domain keywords such as Generative AI, RAG, Vector Databases, Prompt Engineering, Python, and LLM APIs.
- Never fabricate metrics; highlight verified test coverage, latency, or structural outcomes.

## Technical Interview Focus Areas
1. How Transformer self-attention (`QK^T / sqrt(d_k)`) enables parallel token modeling.
2. Trade-offs between zero-shot, few-shot, and fine-tuning vs. RAG.
3. Handling LLM API rate limits, structured JSON outputs, and agent safety guardrails.
