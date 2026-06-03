"""
Teacher Agent — Core LangGraph Orchestrator
The main agentic loop: classify → retrieve → generate → verify → format → respond.
"""

from typing import TypedDict, Annotated, Optional
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import operator

from agent.rag_retriever import RAGRetriever, RetrievalResult
from agent.self_checker import SelfChecker
from agent.format_adapter import FormatAdapter, OutputFormat, FormattedOutput


# ─── Agent State ───────────────────────────────────────────────────────────────

class TeacherState(TypedDict):
    question: str
    subject: Optional[str]
    preferred_format: OutputFormat
    retrieval: Optional[RetrievalResult]
    context_str: Optional[str]
    raw_answer: Optional[str]
    check_passed: bool
    retry_count: int
    final_output: Optional[FormattedOutput]
    error_message: Optional[str]


# ─── Prompts ───────────────────────────────────────────────────────────────────

SUBJECT_CLASSIFIER_PROMPT = """You are a subject classifier for an AI/ML tutoring system.
Given a student's question, identify the subject from: llms, ml_dl, agentic_ai, interview_prep, general.
Also extract any difficulty level: beginner, intermediate, expert.

Respond ONLY with JSON: {{"subject": "...", "difficulty": "..."}}
"""

TEACHER_SYSTEM_PROMPT = """You are an expert AI/ML teacher with deep knowledge of:
- Large Language Models (LLMs), Transformers, RAG, fine-tuning, prompting
- Machine Learning and Deep Learning fundamentals
- Agentic AI, LangGraph, multi-agent systems, AI evaluation
- Interview preparation for AI/ML engineering roles

CRITICAL RULE: You MUST only answer based on the provided context below.
If the answer cannot be found in the context, say:
"I don't have reliable information on this specific topic in my knowledge base.
Let me tell you what I do know, or please ask me to clarify the question."

DO NOT make up facts, statistics, or technical claims not supported by the context.

Context from knowledge base:
{context}

Difficulty level: {difficulty}
{format_instructions}
"""


# ─── Agent Nodes ───────────────────────────────────────────────────────────────

class TeacherAgent:
    MAX_RETRIES = 2

    def __init__(
        self,
        llm_model: str = "gpt-4o",
        checker_model: str = "gpt-4o-mini",
    ):
        self.llm = ChatOpenAI(model=llm_model, temperature=0.3)
        self.retriever = RAGRetriever()
        self.checker = SelfChecker(model=checker_model)
        self.formatter = FormatAdapter()
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(TeacherState)

        graph.add_node("classify_intent", self._classify_intent)
        graph.add_node("retrieve_context", self._retrieve_context)
        graph.add_node("generate_answer", self._generate_answer)
        graph.add_node("self_check", self._self_check)
        graph.add_node("format_output", self._format_output)
        graph.add_node("handle_uncertainty", self._handle_uncertainty)

        graph.set_entry_point("classify_intent")
        graph.add_edge("classify_intent", "retrieve_context")
        graph.add_edge("retrieve_context", "generate_answer")
        graph.add_edge("generate_answer", "self_check")

        graph.add_conditional_edges(
            "self_check",
            self._should_retry_or_continue,
            {
                "format_output": "format_output",
                "regenerate": "generate_answer",
                "uncertainty": "handle_uncertainty",
            },
        )

        graph.add_edge("format_output", END)
        graph.add_edge("handle_uncertainty", END)

        return graph.compile()

    # ── Node: Classify Intent ──────────────────────────────────────────────────

    def _classify_intent(self, state: TeacherState) -> TeacherState:
        """Classify subject and detect preferred output format."""
        import json

        # Detect format preference from question wording
        detected_format = self.formatter.detect_format(state["question"])

        # Classify subject using LLM
        response = self.llm.invoke([
            SystemMessage(content=SUBJECT_CLASSIFIER_PROMPT),
            HumanMessage(content=state["question"]),
        ])
        try:
            data = json.loads(response.content)
            subject = data.get("subject", "general")
            difficulty = data.get("difficulty", "intermediate")
        except Exception:
            subject = "general"
            difficulty = "intermediate"

        return {
            **state,
            "subject": subject,
            "preferred_format": state.get("preferred_format") or detected_format,
            "_difficulty": difficulty,
        }

    # ── Node: Retrieve Context ─────────────────────────────────────────────────

    def _retrieve_context(self, state: TeacherState) -> TeacherState:
        """RAG retrieval — fetch relevant knowledge chunks."""
        result = self.retriever.retrieve(
            query=state["question"],
            subject_filter=state.get("subject"),
            top_k=5,
        )
        return {
            **state,
            "retrieval": result,
            "context_str": self.retriever.format_context(result),
        }

    # ── Node: Generate Answer ──────────────────────────────────────────────────

    def _generate_answer(self, state: TeacherState) -> TeacherState:
        """Generate grounded teacher response using retrieved context."""
        fmt = state.get("preferred_format", OutputFormat.TEXT)
        format_instructions = self.formatter.get_format_prompt_suffix(fmt)
        difficulty = state.get("_difficulty", "intermediate")

        system_prompt = TEACHER_SYSTEM_PROMPT.format(
            context=state["context_str"],
            difficulty=difficulty,
            format_instructions=format_instructions,
        )

        response = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=state["question"]),
        ])

        return {**state, "raw_answer": response.content}

    # ── Node: Self-Check ──────────────────────────────────────────────────────

    def _self_check(self, state: TeacherState) -> TeacherState:
        """Verify answer faithfulness against retrieved context."""
        check = self.checker.verify(
            question=state["question"],
            context=state["context_str"],
            answer=state["raw_answer"],
        )
        return {
            **state,
            "check_passed": check.verdict == "PASS",
            "_check_result": check,
        }

    # ── Conditional Edge ──────────────────────────────────────────────────────

    def _should_retry_or_continue(self, state: TeacherState) -> str:
        retry_count = state.get("retry_count", 0)

        if state["check_passed"]:
            return "format_output"
        elif retry_count < self.MAX_RETRIES:
            state["retry_count"] = retry_count + 1
            return "regenerate"
        else:
            return "uncertainty"

    # ── Node: Format Output ───────────────────────────────────────────────────

    def _format_output(self, state: TeacherState) -> TeacherState:
        """Adapt answer to student's preferred format."""
        output = self.formatter.adapt(
            raw_answer=state["raw_answer"],
            fmt=state.get("preferred_format", OutputFormat.TEXT),
            question=state["question"],
        )
        return {**state, "final_output": output}

    # ── Node: Handle Uncertainty ──────────────────────────────────────────────

    def _handle_uncertainty(self, state: TeacherState) -> TeacherState:
        """Gracefully handle low-confidence or unverifiable answers."""
        msg = self.checker.format_uncertainty_message(state["question"])
        output = FormattedOutput(
            format=OutputFormat.TEXT,
            content=msg,
        )
        return {**state, "final_output": output, "error_message": "low_confidence"}

    # ── Public API ────────────────────────────────────────────────────────────

    def ask(
        self,
        question: str,
        subject: Optional[str] = None,
        preferred_format: Optional[OutputFormat] = None,
    ) -> FormattedOutput:
        """
        Main entry point — student asks a question, teacher responds.

        Args:
            question: Student's question
            subject: Optional subject hint (e.g. "llms", "ml_dl")
            preferred_format: Optional explicit format override

        Returns:
            FormattedOutput with content, mermaid diagram, audio path, etc.
        """
        initial_state: TeacherState = {
            "question": question,
            "subject": subject,
            "preferred_format": preferred_format or OutputFormat.TEXT,
            "retrieval": None,
            "context_str": None,
            "raw_answer": None,
            "check_passed": False,
            "retry_count": 0,
            "final_output": None,
            "error_message": None,
        }

        final_state = self.graph.invoke(initial_state)
        return final_state["final_output"]
