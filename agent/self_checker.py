"""
Self-Checker — Anti-Hallucination Layer 2
LLM-as-judge: verifies the generated answer is faithful to retrieved context.
"""

from dataclasses import dataclass
from openai import OpenAI
import json


@dataclass
class CheckResult:
    is_faithful: bool
    confidence_score: float  # 0-1
    issues: list[str]
    verdict: str  # "PASS", "FAIL", "UNCERTAIN"


SELF_CHECK_PROMPT = """You are an expert fact-checker for an educational AI system.

A student asked: "{question}"

The AI teacher retrieved this context from its knowledge base:
{context}

The AI teacher generated this answer:
{answer}

Your job: Verify if the answer is FAITHFUL to the retrieved context.

Check for:
1. Are all facts in the answer supported by the context?
2. Does the answer make claims NOT present in the context?
3. Are there any contradictions between the answer and context?
4. Is the answer relevant to the question?

Respond ONLY with valid JSON in this exact format:
{{
  "is_faithful": true/false,
  "confidence_score": 0.0-1.0,
  "issues": ["issue1", "issue2"] or [],
  "verdict": "PASS" or "FAIL" or "UNCERTAIN"
}}
"""


class SelfChecker:
    """
    LLM-as-judge that verifies answer faithfulness against retrieved context.
    Uses a separate, lower-cost LLM call (gpt-4o-mini or claude-haiku).
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        self.client = OpenAI()
        self.model = model

    def verify(
        self, question: str, context: str, answer: str
    ) -> CheckResult:
        """
        Verify that the answer is grounded in the retrieved context.

        Returns CheckResult with verdict (PASS/FAIL/UNCERTAIN).
        """
        prompt = SELF_CHECK_PROMPT.format(
            question=question,
            context=context,
            answer=answer,
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,  # Deterministic for verification
            max_tokens=300,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content
        data = json.loads(raw)

        return CheckResult(
            is_faithful=data.get("is_faithful", False),
            confidence_score=float(data.get("confidence_score", 0.0)),
            issues=data.get("issues", []),
            verdict=data.get("verdict", "UNCERTAIN"),
        )

    def format_uncertainty_message(self, question: str) -> str:
        """Return a safe fallback message when answer fails verification."""
        return (
            f"I want to make sure I give you accurate information about '{question}'. "
            "My retrieved knowledge doesn't have enough reliable context to answer this with confidence. "
            "I'd recommend checking the official documentation or a trusted textbook. "
            "Would you like me to try rephrasing your question or explore a related topic I'm more confident about?"
        )
