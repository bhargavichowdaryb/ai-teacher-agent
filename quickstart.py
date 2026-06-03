"""
Quickstart — Run this first to test your AI Teacher Agent.
Seeds the knowledge base and asks a few demo questions.

Usage: python quickstart.py
"""

import os
from dotenv import load_dotenv
load_dotenv()

print("🎓 AI Teacher Agent — Quickstart\n")

# Step 1: Seed demo knowledge
print("Step 1: Seeding knowledge base with demo content...")
from ingestion.ingest_documents import seed_demo_knowledge
seed_demo_knowledge()
print()

# Step 2: Test the agent
print("Step 2: Testing the agent with sample questions...\n")
from agent.teacher_agent import TeacherAgent
from agent.format_adapter import OutputFormat

agent = TeacherAgent()

test_cases = [
    ("What is the attention mechanism in transformers?", "llms", OutputFormat.TEXT),
    ("Explain RAG like a story", "llms", OutputFormat.STORY),
    ("What is LangGraph? Show me a diagram", "agentic_ai", OutputFormat.VISUAL),
    ("What are common LLM interview questions?", "interview_prep", OutputFormat.TEXT),
]

for question, subject, fmt in test_cases:
    print(f"{'='*60}")
    print(f"❓ Question: {question}")
    print(f"📚 Subject: {subject} | Format: {fmt.value}")
    print()

    output = agent.ask(question=question, subject=subject, preferred_format=fmt)
    print(output.content[:500] + ("..." if len(output.content) > 500 else ""))

    if output.mermaid_diagram:
        print(f"\n[Mermaid diagram generated: {len(output.mermaid_diagram)} chars]")
    if output.audio_file_path:
        print(f"\n[Audio saved: {output.audio_file_path}]")
    print()

print("✅ Quickstart complete! Run the UI with:")
print("   streamlit run frontend/streamlit_app.py")
print("   OR")
print("   uvicorn api.main:app --reload  (for the API)")
