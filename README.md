# 🎓 AI Teacher Agent

An intelligent tutoring agent that acts like a real teacher — answering student questions on AI/ML subjects in their preferred learning format, grounded in a curated knowledge base to eliminate hallucination.

## Features

- **Anti-hallucination** — RAG grounding + LLM self-checker (two layers)
- **Multi-format output** — Text, Story/Analogy, Visual Diagram, Audio, Video Script
- **Subject coverage** — LLMs & GenAI, ML/DL Fundamentals, Agentic AI, Interview Prep
- **Stateful agent** — LangGraph-powered with retry logic
- **FastAPI backend** + **Streamlit frontend**

## Quick Demo (no API key needed)

```bash
pip install flask
python demo_app.py
# Open http://localhost:5000
```

## Full Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # Add your OpenAI API key
python ingestion/ingest_documents.py --seed
streamlit run frontend/streamlit_app.py
```

## Project Structure

```
ai-teacher-agent/
├── agent/
│   ├── teacher_agent.py      # LangGraph agent orchestrator
│   ├── rag_retriever.py      # RAG pipeline (ChromaDB)
│   ├── self_checker.py       # Hallucination verifier
│   └── format_adapter.py     # Multi-format output handler
├── ingestion/
│   └── ingest_documents.py   # Knowledge base ingestion
├── api/
│   └── main.py               # FastAPI REST API
├── frontend/
│   └── streamlit_app.py      # Student-facing UI
├── tests/
│   └── test_hallucination.py # Anti-hallucination tests
├── demo_app.py               # Standalone demo (Flask, no API key)
└── requirements.txt
```

## Tech Stack

| Layer | Technology |
|---|---|
| Agent Orchestration | LangGraph |
| LLM | OpenAI GPT-4o / Anthropic Claude |
| Vector Store | ChromaDB |
| Embeddings | sentence-transformers |
| API | FastAPI |
| Frontend | Streamlit |
| Audio | gTTS |

## Interview Talking Points

- **RAG pipeline** — ChromaDB vector search with confidence thresholds
- **LangGraph** — Stateful, cyclical agent with retry logic
- **Hallucination prevention** — Dual-layer: RAG grounding + LLM-as-judge self-checker
- **Multi-modal** — Five output formats from a single agent
- **Evaluation** — RAGAS framework for faithfulness, relevancy, recall

---
Built with ❤️ for AI/ML interview preparation
