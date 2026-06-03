"""
AI Teacher Agent — Streamlit Frontend
Student-facing UI for asking questions and choosing preferred learning format.

Run: streamlit run frontend/streamlit_app.py
"""

import streamlit as st
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agent.teacher_agent import TeacherAgent
from agent.format_adapter import OutputFormat

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Teacher Agent",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/teacher.png", width=80)
    st.title("🎓 AI Teacher")
    st.caption("Your personal AI/ML interview tutor")
    st.divider()

    subject = st.selectbox(
        "📚 Subject",
        options=["Auto-detect", "llms", "ml_dl", "agentic_ai", "interview_prep"],
        help="Select the subject or let the agent detect it automatically",
    )

    format_choice = st.radio(
        "🎨 How do you learn best?",
        options=["Text", "Story / Analogy", "Visual Diagram", "Audio", "Video Script"],
        help="Choose your preferred explanation format",
    )

    st.divider()
    st.caption("💡 Tip: This agent only answers from its knowledge base — no hallucination!")

FORMAT_MAP = {
    "Text": OutputFormat.TEXT,
    "Story / Analogy": OutputFormat.STORY,
    "Visual Diagram": OutputFormat.VISUAL,
    "Audio": OutputFormat.AUDIO,
    "Video Script": OutputFormat.VIDEO_SCRIPT,
}

# ─── Initialize Agent ─────────────────────────────────────────────────────────
@st.cache_resource
def load_agent():
    return TeacherAgent()

agent = load_agent()

# ─── Chat History ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("Ask Your AI Teacher 🎓")
st.caption("Ask anything about LLMs, ML/DL, Agentic AI, or interview prep")

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("mermaid"):
            st.code(msg["mermaid"], language="mermaid")
        if msg.get("audio"):
            st.audio(msg["audio"])

# ─── Input ────────────────────────────────────────────────────────────────────
question = st.chat_input("Ask a question... (e.g. 'What is attention mechanism?')")

if question:
    # Show student message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Get agent response
    with st.chat_message("assistant"):
        with st.spinner("🤔 Your teacher is thinking..."):
            try:
                output = agent.ask(
                    question=question,
                    subject=None if subject == "Auto-detect" else subject,
                    preferred_format=FORMAT_MAP[format_choice],
                )

                st.markdown(output.content)

                # Show mermaid diagram if generated
                if output.mermaid_diagram:
                    st.subheader("📊 Visual Diagram")
                    st.code(output.mermaid_diagram, language="mermaid")

                # Show audio player if generated
                if output.audio_file_path and os.path.exists(output.audio_file_path):
                    st.subheader("🔊 Audio Explanation")
                    st.audio(output.audio_file_path)

                # Format badge
                st.caption(f"Format: {output.format.value.upper()} | Subject: {subject}")

                # Save to history
                msg_data = {
                    "role": "assistant",
                    "content": output.content,
                    "mermaid": output.mermaid_diagram,
                    "audio": output.audio_file_path,
                }
                st.session_state.messages.append(msg_data)

            except Exception as e:
                error_msg = f"⚠️ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
