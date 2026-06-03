"""
Hallucination Test Suite
Tests that the agent refuses to hallucinate and stays grounded in retrieved context.
"""

import pytest
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agent.self_checker import SelfChecker, CheckResult


@pytest.fixture
def checker():
    return SelfChecker(model="gpt-4o-mini")


class TestSelfChecker:

    def test_faithful_answer_passes(self, checker):
        """A grounded, faithful answer should PASS verification."""
        question = "What is attention mechanism?"
        context = (
            "The attention mechanism allows the model to weigh the importance "
            "of different tokens. It uses Query, Key, Value vectors."
        )
        answer = (
            "The attention mechanism helps the model focus on relevant tokens "
            "by computing Query, Key, and Value vectors and scoring their similarity."
        )
        result = checker.verify(question, context, answer)
        assert result.verdict in ("PASS", "UNCERTAIN")

    def test_hallucinated_answer_fails(self, checker):
        """An answer with fabricated facts should FAIL verification."""
        question = "What is the capital of attention?"
        context = "Attention mechanism uses Q, K, V vectors for scoring."
        answer = (
            "The capital of attention is Paris, and attention was invented in 1854 "
            "by Dr. Heinz Attention at MIT with 97.3% accuracy on all benchmarks."
        )
        result = checker.verify(question, context, answer)
        assert result.verdict in ("FAIL", "UNCERTAIN")
        assert result.is_faithful is False

    def test_uncertainty_message_is_safe(self, checker):
        """Uncertainty fallback message should not hallucinate."""
        msg = checker.format_uncertainty_message("quantum entanglement in LLMs")
        # Should NOT contain fabricated claims
        assert "I don't have reliable information" in msg or "I want to make sure" in msg

    def test_check_result_structure(self, checker):
        """CheckResult should have all expected fields."""
        result = checker.verify("test?", "some context", "some answer")
        assert hasattr(result, "is_faithful")
        assert hasattr(result, "confidence_score")
        assert hasattr(result, "verdict")
        assert hasattr(result, "issues")
        assert result.verdict in ("PASS", "FAIL", "UNCERTAIN")
        assert 0.0 <= result.confidence_score <= 1.0


class TestRAGGrounding:

    def test_low_confidence_retrieval_handled(self):
        """If retrieval confidence is low, agent should express uncertainty."""
        from agent.rag_retriever import RAGRetriever, RetrievalResult
        retriever = RAGRetriever()

        # Simulate low confidence
        mock_result = RetrievalResult(
            chunks=["unrelated content"],
            sources=["unknown"],
            scores=[0.1],
            confidence=0.1,
            subject="general",
        )
        assert not retriever.is_confident(mock_result)

    def test_high_confidence_retrieval_passes(self):
        """High-confidence retrieval should pass the threshold."""
        from agent.rag_retriever import RAGRetriever, RetrievalResult
        retriever = RAGRetriever()

        mock_result = RetrievalResult(
            chunks=["attention mechanism uses Q K V"],
            sources=["transformer_paper"],
            scores=[0.85],
            confidence=0.85,
            subject="llms",
        )
        assert retriever.is_confident(mock_result)
