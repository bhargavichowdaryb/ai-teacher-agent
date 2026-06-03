"""
Grade 4 Textbook RAG Ingestion Pipeline
========================================
Extracts text from all 4 SCERT AP Grade 4 textbooks and loads them
into ChromaDB for RAG-based question answering.

Subjects:
  - English  (Blossoms 4)
  - Maths    (Maths Magic 4, Semester 1)
  - EVS      (Our World 4, Semester 1)
  - Telugu   (తెలుగు తోట 4)

Usage:
  # Ingest all subjects at once
  python ingestion/ingest_grade4_textbooks.py --all

  # Ingest one subject
  python ingestion/ingest_grade4_textbooks.py --subject english

  # Check what's in the DB
  python ingestion/ingest_grade4_textbooks.py --status
"""

import os
import sys
import json
import argparse
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent.parent
KB_DIR   = BASE_DIR / "knowledge_base" / "grade4"
CHROMA_DIR = BASE_DIR / "chroma_db"

SUBJECT_CONFIG = {
    "english": {
        "pdf":      KB_DIR / "english" / "4_English_Textbook.pdf",
        "tag":      "grade4_english",
        "book":     "Blossoms 4 - English Reader",
        "grade":    4,
        "board":    "SCERT AP",
        "units": [
            (1,  "Three Butterflies",      "June-July",  1,  15),
            (2,  "Major Dhyan Chand",      "August",     16, 27),
            (3,  "A Trip of Memories",     "September",  28, 46),
            (4,  "Swami Vivekananda",      "October",    47, 61),
            (5,  "The Magic Fish",         "November",   62, 74),
            (6,  "The Seed of Truth",      "December",   75, 87),
            (7,  "Birbal Caught the Thief","January",    88, 101),
            (8,  "The Tree and the River", "February",   102, 120),
        ]
    },
    "maths": {
        "pdf":      KB_DIR / "maths" / "4_Maths_SEM-1_Textbook.pdf",
        "tag":      "grade4_maths",
        "book":     "Maths Magic 4 (Semester 1)",
        "grade":    4,
        "board":    "SCERT AP",
        "units": [
            (1, "Let's Recall",    "June",      2,   27),
            (2, "Large Numbers",   "July",      28,  59),
            (3, "Addition",        "August",    60,  81),
            (4, "Subtraction",     "September", 82,  113),
            (5, "Multiplication",  "October",   114, 139),
        ]
    },
    "evs": {
        "pdf":      KB_DIR / "evs" / "4_EVS_SEM-1_TB.pdf",
        "tag":      "grade4_evs",
        "book":     "Our World - Environmental Studies 4 (Semester 1)",
        "grade":    4,
        "board":    "SCERT AP",
        "units": [
            (1, "Family",            "June",      2,   23),
            (2, "Green World",       "July",      24,  39),
            (3, "Animals Around Us", "July",      40,  55),
            (4, "Sense Organs",      "August",    56,  77),
            (5, "Eat Together",      "September", 78,  93),
            (6, "Water",             "October",   94,  109),
        ]
    },
    "telugu": {
        "pdf":      KB_DIR / "telugu" / "4_Telugu_Textbook.pdf",
        "tag":      "grade4_telugu",
        "book":     "తెలుగు తోట 4 (Telugu Vachakam)",
        "grade":    4,
        "board":    "SCERT AP",
        "units": [
            (1, "Gandhi Mahatmudu",      "June-July",  1,  6),
            (2, "Gopal Telivi",          "July",       7,  14),
            (3, "Desamunu Preminchumanna","August",    15, 26),
            (4, "Parivartana",           "September",  27, 36),
            (5, "Satyamahima",           "October",    37, 48),
            (6, "Muggulo Sankranti",     "November",   49, 60),
            (7, "Padyaratnalu",          "December",   61, 70),
            (8, "Barrister Parvateesham","January",    71, 82),
            (9, "Raju-Kavi",             "February",   83, 94),
        ]
    }
}


# ── ChromaDB Setup ─────────────────────────────────────────────────────────────

def get_collection(collection_name: str = "grade4_teacher_kb"):
    import chromadb
    from chromadb.utils import embedding_functions
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )


# ── PDF Text Extraction ────────────────────────────────────────────────────────

def extract_pages_from_pdf(pdf_path: Path, start_page: int, end_page: int) -> str:
    """Extract text from specific pages of a PDF using PyPDF2 or pdfminer."""
    try:
        import pypdf
        text_parts = []
        reader = pypdf.PdfReader(str(pdf_path))
        total = len(reader.pages)
        # Adjust page indices (PDF pages are 0-indexed but our map uses content pages)
        # Add offset for front matter (~10 pages for these textbooks)
        FRONT_MATTER_OFFSET = 10
        p_start = min(start_page + FRONT_MATTER_OFFSET - 1, total - 1)
        p_end   = min(end_page   + FRONT_MATTER_OFFSET,     total)
        for i in range(p_start, p_end):
            page = reader.pages[i]
            text = page.extract_text()
            if text and text.strip():
                text_parts.append(text.strip())
        return "\n\n".join(text_parts)
    except ImportError:
        print("  ⚠️  pypdf not installed. Run: pip install pypdf")
        return ""
    except Exception as e:
        print(f"  ⚠️  PDF extraction error: {e}")
        return ""


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks."""
    if not text:
        return []
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


# ── Ingestion ─────────────────────────────────────────────────────────────────

def ingest_subject(subject: str, collection_name: str = "grade4_teacher_kb"):
    """Ingest all units of a subject into ChromaDB."""
    config = SUBJECT_CONFIG[subject]
    pdf_path = config["pdf"]

    if not pdf_path.exists():
        print(f"  ❌ PDF not found: {pdf_path}")
        print(f"     Please ensure the PDF is in: {pdf_path.parent}")
        return 0

    print(f"\n📚 Ingesting: {config['book']}")
    print(f"   PDF: {pdf_path.name} ({pdf_path.stat().st_size // 1024 // 1024}MB)")

    collection = get_collection(collection_name)
    total_chunks = 0

    for unit_num, unit_title, month, page_start, page_end in config["units"]:
        print(f"   → Unit {unit_num}: {unit_title} (pages {page_start}-{page_end})")

        # Extract text from PDF pages
        raw_text = extract_pages_from_pdf(pdf_path, page_start, page_end)

        if not raw_text:
            # Fallback: add metadata-only chunk so the unit is still searchable
            raw_text = (
                f"Unit {unit_num}: {unit_title}\n"
                f"Subject: {subject.upper()}, Grade 4\n"
                f"Month: {month}, Pages: {page_start}-{page_end}\n"
                f"Book: {config['book']}\n"
                f"This unit covers content from {page_start} to {page_end}."
            )

        chunks = chunk_text(raw_text)
        if not chunks:
            chunks = [raw_text]

        ids, texts, metas = [], [], []
        for ci, chunk in enumerate(chunks):
            chunk_id = f"{subject}_u{unit_num}_c{ci}"
            ids.append(chunk_id)
            texts.append(chunk)
            metas.append({
                "subject":    subject,
                "grade":      str(config["grade"]),
                "board":      config["board"],
                "book":       config["book"],
                "unit_num":   str(unit_num),
                "unit_title": unit_title,
                "month":      month,
                "page_start": str(page_start),
                "page_end":   str(page_end),
                "tag":        config["tag"],
            })

        # Add in batches of 50
        batch_size = 50
        for b in range(0, len(ids), batch_size):
            collection.add(
                ids=ids[b:b+batch_size],
                documents=texts[b:b+batch_size],
                metadatas=metas[b:b+batch_size],
            )

        total_chunks += len(chunks)
        print(f"      ✅ {len(chunks)} chunks added")

    print(f"   📊 Total: {total_chunks} chunks for {subject}")
    return total_chunks


def ingest_all():
    """Ingest all 4 subjects."""
    print("\n🎓 Grade 4 AI Teacher — Full Knowledge Base Ingestion")
    print("=" * 55)
    grand_total = 0
    for subject in SUBJECT_CONFIG:
        n = ingest_subject(subject)
        grand_total += n
    print(f"\n✅ Done! Total chunks across all subjects: {grand_total}")
    print(f"   ChromaDB saved to: {CHROMA_DIR}")


def show_status():
    """Show what's currently in ChromaDB."""
    try:
        collection = get_collection()
        count = collection.count()
        print(f"\n📊 ChromaDB Status")
        print(f"   Collection: grade4_teacher_kb")
        print(f"   Total chunks: {count}")

        if count > 0:
            # Show breakdown by subject
            for subject, cfg in SUBJECT_CONFIG.items():
                results = collection.get(where={"subject": subject})
                n = len(results["ids"])
                print(f"   {subject.upper():10s}: {n} chunks")
    except Exception as e:
        print(f"   ⚠️  Could not read ChromaDB: {e}")
        print("   Run ingestion first: python ingestion/ingest_grade4_textbooks.py --all")


# ── Query Test ────────────────────────────────────────────────────────────────

def test_query(question: str, subject: str = None):
    """Test retrieval for a question."""
    try:
        from chromadb.utils import embedding_functions
        embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        collection = get_collection()
        where = {"subject": subject} if subject else None
        results = collection.query(
            query_texts=[question],
            n_results=3,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        print(f"\n🔍 Query: {question}")
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ), 1):
            score = round(1 - dist, 3)
            print(f"\n  Result {i} (score: {score})")
            print(f"  Subject: {meta['subject'].upper()} | Unit: {meta['unit_title']} | Month: {meta['month']}")
            print(f"  Text: {doc[:200]}...")
    except Exception as e:
        print(f"❌ Query failed: {e}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Grade 4 Textbook RAG Ingestion Pipeline"
    )
    parser.add_argument("--all",     action="store_true", help="Ingest all 4 subjects")
    parser.add_argument("--subject", choices=list(SUBJECT_CONFIG.keys()), help="Ingest one subject")
    parser.add_argument("--status",  action="store_true", help="Show DB status")
    parser.add_argument("--test",    type=str, metavar="QUESTION", help="Test a query")
    args = parser.parse_args()

    if args.all:
        ingest_all()
    elif args.subject:
        ingest_subject(args.subject)
    elif args.status:
        show_status()
    elif args.test:
        test_query(args.test)
    else:
        print(__doc__)
        print("\nExamples:")
        print("  python ingestion/ingest_grade4_textbooks.py --all")
        print("  python ingestion/ingest_grade4_textbooks.py --subject maths")
        print("  python ingestion/ingest_grade4_textbooks.py --status")
        print('  python ingestion/ingest_grade4_textbooks.py --test "What is addition?"')
