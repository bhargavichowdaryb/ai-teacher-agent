"""
FastAPI Backend — AI Teacher Agent REST API
Exposes the teacher agent as an HTTP API for integration with any frontend.

Run: uvicorn api.main:app --reload
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agent.teacher_agent import TeacherAgent
from agent.format_adapter import OutputFormat


app = FastAPI(
    title="AI Teacher Agent API",
    description="Intelligent tutoring agent for AI/ML interview preparation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Singleton agent (loaded once) ────────────────────────────────────────────
_agent: Optional[TeacherAgent] = None

def get_agent() -> TeacherAgent:
    global _agent
    if _agent is None:
        _agent = TeacherAgent()
    return _agent


# ─── Request / Response Models ────────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str = Field(..., description="Student's question")
    subject: Optional[str] = Field(None, description="Subject: llms | ml_dl | agentic_ai | interview_prep")
    format: Optional[str] = Field("text", description="Output format: text | story | visual | audio | video_script")

class TeacherResponse(BaseModel):
    answer: str
    format: str
    subject: Optional[str]
    mermaid_diagram: Optional[str] = None
    audio_file_path: Optional[str] = None
    confidence: Optional[str] = None


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "AI Teacher Agent is running 🎓", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=TeacherResponse)
def ask_teacher(request: QuestionRequest):
    """
    Ask the AI teacher a question and get a grounded, verified answer.
    """
    # Map format string to enum
    format_map = {
        "text": OutputFormat.TEXT,
        "story": OutputFormat.STORY,
        "visual": OutputFormat.VISUAL,
        "audio": OutputFormat.AUDIO,
        "video_script": OutputFormat.VIDEO_SCRIPT,
    }
    fmt = format_map.get(request.format or "text", OutputFormat.TEXT)

    try:
        agent = get_agent()
        output = agent.ask(
            question=request.question,
            subject=request.subject,
            preferred_format=fmt,
        )
        return TeacherResponse(
            answer=output.content,
            format=output.format.value,
            subject=request.subject,
            mermaid_diagram=output.mermaid_diagram,
            audio_file_path=output.audio_file_path,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/subjects")
def list_subjects():
    """List available subjects."""
    return {
        "subjects": [
            {"id": "llms", "name": "LLMs & Generative AI"},
            {"id": "ml_dl", "name": "ML / DL Fundamentals"},
            {"id": "agentic_ai", "name": "Agentic AI & Testing"},
            {"id": "interview_prep", "name": "Interview Preparation"},
        ]
    }


@app.get("/formats")
def list_formats():
    """List available output formats."""
    return {
        "formats": [
            {"id": "text", "name": "Text Explanation", "icon": "📝"},
            {"id": "story", "name": "Story / Analogy", "icon": "📖"},
            {"id": "visual", "name": "Visual Diagram", "icon": "🖼️"},
            {"id": "audio", "name": "Audio (TTS)", "icon": "🔊"},
            {"id": "video_script", "name": "Video Script", "icon": "🎥"},
        ]
    }
