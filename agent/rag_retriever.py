"""
RAG Retriever — Anti-Hallucination Layer 1
Embeds student questions, searches ChromaDB, returns grounded context chunks.
"""

from typing import Optional
import chromadb
from chromadb.utils import embedding_functions
from dataclasses import dataclass


@dataclass
class RetrievalResult:
    chunks: list[str]
    sources: list[str]
    scores: list[float]
    confidence: float  # 0-1, average top-k similarity
    subject: str


class RAGRetriever:
    """
    Retrieves relevant knowledge chunks from ChromaDB.
    Uses sentence-transformers embeddings (free, no API key needed).
    """

    CONFIDENCE_THRESHOLD = 0.45  # Below this → agent says "I'm not sure"

    def __init__(self, collection_name: str = "ai_teacher_knowledge"):
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def retrieve(
        self,
        query: str,
        subject_filter: Optional[str] = None,
        top_k: int = 5,
    ) -> RetrievalResult:
        """
        Retrieve top-k relevant chunks for a student question.

        Args:
            query: The student's question
            subject_filter: Optional subject tag (e.g. "llms", "ml_dl", "agentic_ai")
            top_k: Number of chunks to retrieve

        Returns:
            RetrievalResult with chunks, sources, scores, and confidence
        """
        where_filter = {"subject": subject_filter} if subject_filter else None

        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        chunks = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        # ChromaDB cosine distance → similarity score (1 - distance)
        scores = [round(1 - d, 4) for d in distances]
        sources = [m.get("source", "unknown") for m in metadatas]
        subject = subject_filter or metadatas[0].get("subject", "general") if metadatas else "general"

        # Confidence = average of top-3 scores
        top_scores = scores[:3] if len(scores) >= 3 else scores
        confidence = sum(top_scores) / len(top_scores) if top_scores else 0.0

        return RetrievalResult(
            chunks=chunks,
            sources=sources,
            scores=scores,
            confidence=round(confidence, 4),
            subject=subject,
        )

    def is_confident(self, result: RetrievalResult) -> bool:
        """Returns True if retrieval confidence is above threshold."""
        return result.confidence >= self.CONFIDENCE_THRESHOLD

    def format_context(self, result: RetrievalResult) -> str:
        """Format retrieved chunks into a context string for the LLM prompt."""
        context_parts = []
        for i, (chunk, source, score) in enumerate(
            zip(result.chunks, result.sources, result.scores), 1
        ):
            context_parts.append(
                f"[Context {i} | Source: {source} | Relevance: {score:.2f}]\n{chunk}"
            )
        return "\n\n---\n\n".join(context_parts)
