from ingestion.load_resumes import load_resumes
from ingestion.split_chunks import get_chunker
from ingestion.generate_embeddings import get_embedding_model
from ingestion.vector_store import create_vector_store, has_embeddings, reset_vector_store

from dotenv import load_dotenv
from llama_index.llms.openai import OpenAI
from llama_index.core import VectorStoreIndex, Settings, StorageContext, Document
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.node_parser import SentenceSplitter

import json
from pathlib import Path
from collections import Counter

load_dotenv()

# -----------------------------
# Global LlamaIndex settings
# -----------------------------
llm = OpenAI(model="gpt-4o-mini")
Settings.embed_model = get_embedding_model()
Settings.chunk_size = 512
Settings.chunk_overlap = 50

# -----------------------------
# Local cache for original documents
# -----------------------------
_CACHE_DIR = Path("./cache")
_DOCS_CACHE = _CACHE_DIR / "docs.jsonl"


def _ensure_cache_dir() -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _save_docs_cache(documents) -> None:
    """Persist a minimal snapshot of documents (text + metadata + doc_id)."""
    _ensure_cache_dir()
    with _DOCS_CACHE.open("w", encoding="utf-8") as f:
        for doc in documents:
            payload = {
                "doc_id": getattr(doc, "doc_id", None),
                "text": getattr(doc, "text", "") or "",
                "metadata": getattr(doc, "metadata", {}) or {},
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _load_docs_cache():
    """Reconstruct a list of LlamaIndex Document objects from cache."""
    if not _DOCS_CACHE.exists():
        return None
    docs = []
    with _DOCS_CACHE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            doc = Document(
                text=payload.get("text", ""),
                metadata=payload.get("metadata", {}),
                doc_id=payload.get("doc_id"),
            )
            docs.append(doc)
    return docs


def _split_text_full(text: str, chunk_size: int = 2000, overlap: int = 200):
    """Split text into chunks suitable for map-reduce prompts."""
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_text(text or "")


def extract_candidate_info(text: str) -> str:
    """
    Extract name, professional title, and years of experience across the FULL resume.
    Implements a map-reduce approach over text chunks and returns a concise plain-text summary.
    """
    chunks = _split_text_full(text)
    partials = []

    for i, chunk in enumerate(chunks, 1):
        prompt = f"""
Extract the following fields from the resume fragment #{i} and return STRICT JSON:

{{
  "name": string (or "Not found"),
  "title": string (general professional title/role if possible),
  "years_experience": number or string (estimated years of professional experience)
}}

Fragment:
{chunk}
        """.strip()

        resp = llm.complete(prompt)
        raw = (resp.text or "").strip()

        # Robust JSON parsing with graceful fallback
        try:
            data = json.loads(raw)
        except Exception:
            data = {}
            for line in raw.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    data[k.strip().strip('"').lower()] = v.strip().strip('"')

        name = (data.get("name") or "Not found").strip()
        title = (data.get("title") or "").strip()
        years_raw = (str(data.get("years_experience")) if data.get("years_experience") is not None else "").strip()

        years_num = None
        if years_raw:
            try:
                years_num = float(years_raw)
            except Exception:
                # Try to find a number inside the string
                import re
                m = re.search(r"(\d+(?:\.\d+)?)", years_raw)
                if m:
                    try:
                        years_num = float(m.group(1))
                    except Exception:
                        years_num = None

        partials.append(
            {"name": name, "title": title, "years": years_num, "years_raw": years_raw}
        )

    # Reduce: majority vote for name & title; max years across chunks
    names = [p["name"] for p in partials if p["name"] and p["name"].lower() != "not found"]
    titles = [p["title"] for p in partials if p["title"]]
    years_values = [p["years"] for p in partials if p["years"] is not None]

    final_name = Counter(names).most_common(1)[0][0] if names else "Not found"
    final_title = Counter(titles).most_common(1)[0][0] if titles else "Not found"
    final_years = max(years_values) if years_values else "Not found"

    lines = [
        f"Full name: {final_name}",
        f"\nProfession/Title: {final_title}",
        f"\nYears of experience: {final_years}",
    ]
    return "\n".join(lines)


def summarize_experience(text: str) -> str:
    """
    Create a concise professional summary across the FULL resume using map-reduce.
    Output: 3–4 sentences focused on key skills, achievements, and areas of expertise.
    """
    chunks = _split_text_full(text)
    mini_summaries = []

    for i, chunk in enumerate(chunks, 1):
        prompt = f"""
From resume fragment #{i}, write a 1–2 sentence micro-summary of the candidate's skills,
achievements, and areas of expertise. Be factual and avoid repetition.

Fragment:
{chunk}
        """.strip()

        resp = llm.complete(prompt)
        mini = (resp.text or "").strip()
        if mini:
            mini_summaries.append(mini)

    # Reduce step: merge micro-summaries into a final 3–4 sentence summary
    joined = "\n".join(f"- {m}" for m in mini_summaries[:30])  # limit to keep prompt size under control
    reduce_prompt = f"""
You are given a set of factual bullets derived from a candidate's resume.
Write a final professional summary in 3–4 sentences that emphasizes:
- key skills,
- main achievements,
- core areas of expertise.

Use only the information in the bullets and avoid redundancy.

Bullets:
{joined}
    """.strip()

    final_resp = llm.complete(reduce_prompt)
    return (final_resp.text or "").strip()


def run_pipeline(force_reindex: bool = False):
    """
    Main ingestion pipeline:
      - If a vector store with embeddings exists and docs cache is present → reuse it (no reindex).
      - Otherwise, load, chunk, embed, and persist; then build index.
      - If force_reindex=True, reset the vector store and rebuild from scratch.

    Returns:
        index (VectorStoreIndex): built on top of the vector store & storage context
        documents (list[Document]): original resume documents for the Browse tab
    """
    print("[1/6] Attaching vector store...")
    vector_store, collection = create_vector_store()

    if (not force_reindex) and has_embeddings(collection) and _DOCS_CACHE.exists():
        print("[✓] Reusing existing embeddings and cached documents.")
        documents = _load_docs_cache() or []
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            storage_context=storage_context,
        )
        return index, documents

    if force_reindex:
        print("[!] Force reindex requested — resetting vector store...")
        vector_store, collection = reset_vector_store()

    print("[2/6] Loading resumes from disk...")
    documents = load_resumes()
    print(f"      Loaded {len(documents)} resume documents")

    print("[3/6] Creating ingestion pipeline (chunking + embeddings)...")
    docstore = SimpleDocumentStore()
    pipeline = IngestionPipeline(
        transformations=[
            get_chunker(),          # Sentence-based splitting
            Settings.embed_model,   # Embeddings
        ],
        vector_store=vector_store,
        docstore=docstore,
    )

    print("[4/6] Running pipeline (this may take a while)...")
    nodes = pipeline.run(documents=documents, show_progress=True)

    print("[5/6] Caching original documents (text + metadata)...")
    _save_docs_cache(documents)

    print("[6/6] Building index from vector store...")
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        docstore=docstore,
    )
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context,
    )

    try:
        print(f"      Total nodes created: {len(nodes)}")
        print(f"      Total embeddings in database: {collection.count()}")
    except Exception:
        pass

    return index, documents