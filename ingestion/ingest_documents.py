"""
Knowledge Base Ingestion Pipeline
Loads PDFs, markdown files, and URLs into ChromaDB for RAG retrieval.

Usage:
  python ingestion/ingest_documents.py --subject llms --dir ./knowledge_base/llms
  python ingestion/ingest_documents.py --subject ml_dl --url https://example.com/ml-notes
"""

import argparse
import os
import chromadb
from chromadb.utils import embedding_functions
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    UnstructuredMarkdownLoader,
    WebBaseLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import Optional


SUBJECT_TAGS = ["llms", "ml_dl", "agentic_ai", "interview_prep", "general"]

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64


def get_collection(collection_name: str = "ai_teacher_knowledge"):
    client = chromadb.PersistentClient(path="./chroma_db")
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )


def ingest_directory(
    directory: str,
    subject: str,
    collection_name: str = "ai_teacher_knowledge",
):
    """Load all .pdf and .md files from a directory into ChromaDB."""
    print(f"📁 Loading documents from: {directory}")
    loaders = []

    # PDF files
    pdf_loader = DirectoryLoader(directory, glob="**/*.pdf", loader_cls=PyPDFLoader)
    # Markdown files
    md_loader = DirectoryLoader(
        directory, glob="**/*.md", loader_cls=UnstructuredMarkdownLoader
    )
    loaders.extend([pdf_loader, md_loader])

    docs = []
    for loader in loaders:
        try:
            docs.extend(loader.load())
        except Exception as e:
            print(f"  ⚠️ Loader error: {e}")

    _ingest_docs(docs, subject, collection_name)


def ingest_url(
    url: str,
    subject: str,
    collection_name: str = "ai_teacher_knowledge",
):
    """Load a web page into ChromaDB."""
    print(f"🌐 Loading URL: {url}")
    loader = WebBaseLoader(url)
    docs = loader.load()
    _ingest_docs(docs, subject, collection_name, source=url)


def ingest_text(
    text: str,
    subject: str,
    source: str = "manual",
    collection_name: str = "ai_teacher_knowledge",
):
    """Directly ingest raw text (for quick testing)."""
    from langchain_core.documents import Document
    docs = [Document(page_content=text, metadata={"source": source})]
    _ingest_docs(docs, subject, collection_name, source=source)


def _ingest_docs(docs, subject: str, collection_name: str, source: Optional[str] = None):
    if not docs:
        print("  ⚠️ No documents found.")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    print(f"  ✂️  Split into {len(chunks)} chunks")

    collection = get_collection(collection_name)

    ids, texts, metadatas = [], [], []
    for i, chunk in enumerate(chunks):
        chunk_id = f"{subject}_{source or 'doc'}_{i}".replace("/", "_").replace(".", "_")[:100]
        ids.append(chunk_id)
        texts.append(chunk.page_content)
        metadatas.append({
            "subject": subject,
            "source": source or chunk.metadata.get("source", "unknown"),
            "chunk_index": i,
        })

    collection.add(ids=ids, documents=texts, metadatas=metadatas)
    print(f"  ✅ Ingested {len(chunks)} chunks into ChromaDB (subject: {subject})")


def seed_demo_knowledge():
    """Seed ChromaDB with starter knowledge for quick testing."""
    demo_content = {
        "llms": [
            ("What is attention mechanism?",
             "The attention mechanism in transformers allows the model to weigh the "
             "importance of different words in a sequence when encoding a given word. "
             "It computes query, key, and value vectors for each token. The attention "
             "score between tokens is computed as softmax(QK^T / sqrt(d_k)) * V. "
             "Self-attention lets every position in the sequence attend to all other positions."),

            ("What is RAG?",
             "Retrieval-Augmented Generation (RAG) is a technique that combines retrieval "
             "of relevant documents from a knowledge base with LLM generation. The retriever "
             "fetches top-k relevant chunks using semantic similarity. The generator (LLM) "
             "then uses these chunks as context to produce grounded answers. RAG reduces "
             "hallucination by anchoring responses to retrieved facts."),

            ("What is fine-tuning?",
             "Fine-tuning is the process of continuing training a pre-trained LLM on a "
             "smaller, domain-specific dataset. It adapts the model's weights for a specific "
             "task. Common approaches include full fine-tuning, LoRA (Low-Rank Adaptation), "
             "and QLoRA. Fine-tuning is used when prompt engineering alone is insufficient."),
        ],
        "agentic_ai": [
            ("What is LangGraph?",
             "LangGraph is a library built on top of LangChain for creating stateful, "
             "multi-actor applications with LLMs. It models agent workflows as graphs where "
             "nodes are processing steps and edges are transitions. LangGraph supports cycles "
             "(unlike DAG-only frameworks), making it ideal for agentic loops where an agent "
             "can retry, reflect, or branch based on intermediate results."),

            ("What is an AI agent?",
             "An AI agent is a system where an LLM reasons about a task and decides which "
             "tools to use to accomplish it. Agents follow a loop: Observe → Think → Act. "
             "Tools can include web search, code execution, database queries, and API calls. "
             "Multi-agent systems have specialized agents collaborating on sub-tasks."),
        ],
        "ml_dl": [
            ("What is gradient descent?",
             "Gradient descent is an optimization algorithm used to minimize a loss function "
             "in machine learning. It computes the gradient (partial derivative) of the loss "
             "with respect to model parameters, then updates parameters in the opposite direction "
             "of the gradient: θ = θ - α * ∇L(θ). The learning rate α controls step size. "
             "Variants include SGD, Adam, RMSProp."),

            ("What is overfitting?",
             "Overfitting occurs when a model learns the training data too well, including noise "
             "and irrelevant patterns, leading to poor generalization on unseen data. Signs: low "
             "training loss, high validation loss. Remedies: regularization (L1/L2), dropout, "
             "early stopping, data augmentation, and reducing model complexity."),
        ],
        "interview_prep": [
            ("Common LLM interview questions",
             "Key LLM interview topics: (1) Explain transformer architecture and attention. "
             "(2) What is the difference between BERT and GPT? (3) How does RAG work? "
             "(4) What is hallucination and how do you prevent it? (5) Explain fine-tuning vs "
             "prompt engineering. (6) What are embedding models? (7) How do you evaluate LLM outputs? "
             "(8) What is RLHF? (9) Explain tokenization. (10) What are LLM guardrails?"),
        ],
    }

    print("🌱 Seeding demo knowledge base...")
    for subject, entries in demo_content.items():
        for i, (title, content) in enumerate(entries):
            ingest_text(
                text=f"Topic: {title}\n\n{content}",
                subject=subject,
                source=f"demo_{subject}_{i}",
            )
    print("✅ Demo knowledge base ready!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB")
    parser.add_argument("--subject", choices=SUBJECT_TAGS, default="general")
    parser.add_argument("--dir", help="Directory of PDF/MD files to ingest")
    parser.add_argument("--url", help="URL to ingest")
    parser.add_argument("--seed", action="store_true", help="Seed demo knowledge")
    args = parser.parse_args()

    if args.seed:
        seed_demo_knowledge()
    elif args.dir:
        ingest_directory(args.dir, subject=args.subject)
    elif args.url:
        ingest_url(args.url, subject=args.subject)
    else:
        print("Usage: --seed | --dir <path> --subject <tag> | --url <url> --subject <tag>")
