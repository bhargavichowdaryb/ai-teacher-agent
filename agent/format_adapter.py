"""
Format Adapter — Multi-modal Output Handler
Transforms the teacher's answer into the student's preferred learning format.
Supports: text, story/analogy, visual (mermaid diagram), audio (TTS), video script.
"""

from enum import Enum
from dataclasses import dataclass
from typing import Optional
import re


class OutputFormat(str, Enum):
    TEXT = "text"
    STORY = "story"
    VISUAL = "visual"
    AUDIO = "audio"
    VIDEO_SCRIPT = "video_script"


@dataclass
class FormattedOutput:
    format: OutputFormat
    content: str
    mermaid_diagram: Optional[str] = None  # For VISUAL format
    audio_text: Optional[str] = None       # Clean text for TTS
    audio_file_path: Optional[str] = None  # Path to generated MP3


# Keywords that indicate student's preferred format
FORMAT_KEYWORDS = {
    OutputFormat.STORY: [
        "story", "analogy", "like a story", "explain like", "simple", "real life",
        "example from life", "narrative", "imagine", "once upon"
    ],
    OutputFormat.VISUAL: [
        "diagram", "picture", "visual", "show me", "draw", "chart",
        "flowchart", "picture", "image", "graph", "pictorial"
    ],
    OutputFormat.AUDIO: [
        "audio", "speak", "tell me", "voice", "listen", "hear"
    ],
    OutputFormat.VIDEO_SCRIPT: [
        "video", "script", "youtube", "lecture", "presentation", "video format"
    ],
}

# System prompt suffixes per format
FORMAT_PROMPTS = {
    OutputFormat.TEXT: """
Explain clearly as a knowledgeable teacher. Use:
- Simple language first, then technical terms
- One concrete example
- A brief summary at the end
Format with markdown headers and bullet points where helpful.
""",

    OutputFormat.STORY: """
Explain this concept as an engaging story or analogy that a student can relate to.
- Start with a relatable real-world scenario
- Weave the technical concept naturally into the story
- End with a clear "The lesson here is..." conclusion
Make it memorable and fun. No bullet points — pure narrative.
""",

    OutputFormat.VISUAL: """
Explain this concept and also provide a Mermaid.js diagram to illustrate it.
After your text explanation, add a section labeled:
```mermaid
[your diagram here]
```
Use flowcharts, sequence diagrams, or mindmaps as appropriate.
Keep the diagram simple and clear.
""",

    OutputFormat.AUDIO: """
Explain this as if you're speaking directly to the student.
- Use conversational language, no markdown
- Short sentences, natural pauses indicated by "..."
- Warm, encouraging teacher tone
- No bullet points or headers — pure spoken text
""",

    OutputFormat.VIDEO_SCRIPT: """
Write this as a structured video lecture script with:
[INTRO] - Hook the viewer (10-15 seconds)
[CONCEPT] - Core explanation with examples
[VISUAL CUE] - Describe what should appear on screen
[SUMMARY] - Key takeaways
[OUTRO] - Encourage questions
Keep it engaging and educational.
""",
}


class FormatAdapter:
    """
    Detects the student's preferred format and transforms the teacher's answer.
    """

    def detect_format(self, student_input: str) -> OutputFormat:
        """
        Auto-detect preferred format from student's question phrasing.
        Falls back to TEXT if no format keywords found.
        """
        lowered = student_input.lower()
        for fmt, keywords in FORMAT_KEYWORDS.items():
            if any(kw in lowered for kw in keywords):
                return fmt
        return OutputFormat.TEXT

    def get_format_prompt_suffix(self, fmt: OutputFormat) -> str:
        """Return the system prompt addition for the chosen format."""
        return FORMAT_PROMPTS.get(fmt, FORMAT_PROMPTS[OutputFormat.TEXT])

    def adapt(
        self,
        raw_answer: str,
        fmt: OutputFormat,
        question: str,
    ) -> FormattedOutput:
        """
        Post-process the LLM answer for the chosen format.
        """
        if fmt == OutputFormat.VISUAL:
            diagram = self._extract_mermaid(raw_answer)
            return FormattedOutput(
                format=fmt,
                content=raw_answer,
                mermaid_diagram=diagram,
            )

        if fmt == OutputFormat.AUDIO:
            clean_text = self._strip_markdown(raw_answer)
            audio_path = self._generate_audio(clean_text, question)
            return FormattedOutput(
                format=fmt,
                content=raw_answer,
                audio_text=clean_text,
                audio_file_path=audio_path,
            )

        return FormattedOutput(format=fmt, content=raw_answer)

    def _extract_mermaid(self, text: str) -> Optional[str]:
        """Extract mermaid diagram block from LLM response."""
        match = re.search(r"```mermaid\n(.*?)```", text, re.DOTALL)
        return match.group(1).strip() if match else None

    def _strip_markdown(self, text: str) -> str:
        """Remove markdown formatting for clean TTS input."""
        text = re.sub(r"#{1,6}\s+", "", text)       # headers
        text = re.sub(r"\*{1,2}(.+?)\*{1,2}", r"\1", text)  # bold/italic
        text = re.sub(r"`(.+?)`", r"\1", text)       # code
        text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)  # code blocks
        text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)  # links
        text = re.sub(r"^\s*[-•*]\s+", "", text, flags=re.MULTILINE)  # bullets
        return text.strip()

    def _generate_audio(self, text: str, question: str) -> Optional[str]:
        """
        Generate MP3 from text using gTTS.
        Returns file path or None if gTTS is not installed.
        """
        try:
            from gtts import gTTS
            import os
            safe_name = re.sub(r"[^a-z0-9]", "_", question[:30].lower())
            output_path = f"./audio/{safe_name}.mp3"
            os.makedirs("./audio", exist_ok=True)
            tts = gTTS(text=text, lang="en", slow=False)
            tts.save(output_path)
            return output_path
        except ImportError:
            return None  # gTTS not installed; skip audio generation
