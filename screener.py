from functools import lru_cache
import re
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Plus
from sentence_transformers import SentenceTransformer

from utils import extract_resume_text

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _get_embedder() -> SentenceTransformer:
    """Load and cache the sentence-transformer model locally."""
    return SentenceTransformer(EMBEDDING_MODEL)


def _tokenize(text: str) -> list[str]:
    """Lowercase tokenizer preserving technical terms like c++, c#, node.js, 5+."""
    return re.findall(r"[a-z0-9][a-z0-9+#.-]*", text.lower())


def _chunks(text: str, size: int = 120, step: int = 100) -> list[str]:
    """Split text into overlapping word chunks to avoid model token truncation."""
    words = text.split()
    return [" ".join(words[i : i + size]) for i in range(0, len(words), step)] or [""]


def _embed(texts: list[str]) -> np.ndarray:
    """Encode text chunks into L2-normalized float32 embeddings."""
    vecs = _get_embedder().encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype("float32")
    faiss.normalize_L2(vecs)
    return vecs


def _competition_ranks(scores: np.ndarray) -> dict[int, int]:
    """Assign 1-based competition ranks so tied scores receive identical ranks."""
    order = np.argsort(-scores)
    ranks: dict[int, int] = {}
    prev_score: float | None = None
    current_rank = 1

    for pos, idx in enumerate(order, start=1):
        val = round(float(scores[idx]), 6)
        if prev_score is None or val != prev_score:
            current_rank = pos
            prev_score = val
        ranks[int(idx)] = current_rank

    return ranks


def shortlist_resumes(
    uploaded_files: list[Any],
    job_description: str,
    top_k: int = 5,
    semantic_weight: float = 0.5,
    rrf_k: int = 60,
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Rank uploaded PDF resumes against a job description using Hybrid Search:
    chunked FAISS cosine similarity + BM25Plus keyword matching fused via RRF.
    """
    documents: list[dict[str, str]] = []
    skipped: list[str] = []

    for uploaded_file in uploaded_files:
        try:
            uploaded_file.seek(0)
            text = extract_resume_text(uploaded_file)
        except Exception:
            text = ""

        if text:
            documents.append({"filename": uploaded_file.name, "text": text})
        else:
            skipped.append(uploaded_file.name)

    if not documents:
        return [], skipped

    resume_texts = [doc["text"] for doc in documents]

    # 1. Semantic scores via chunked FAISS (best resume chunk per JD chunk)
    jd_vecs = _embed(_chunks(job_description))
    semantic_scores = np.zeros(len(documents), dtype="float32")
    for i, text in enumerate(resume_texts):
        vecs = _embed(_chunks(text))
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        best, _ = index.search(jd_vecs, 1)
        semantic_scores[i] = float(best.mean())

    # 2. Keyword scores via BM25Plus (avoids negative IDF on small batches)
    bm25 = BM25Plus([_tokenize(t) for t in resume_texts])
    bm25_scores = np.array(bm25.get_scores(_tokenize(job_description)), dtype="float32")

    # 3. Tie-aware Reciprocal Rank Fusion (RRF)
    sem_ranks = _competition_ranks(semantic_scores)
    bm25_ranks = _competition_ranks(bm25_scores)
    bm25_weight = 1.0 - semantic_weight
    max_bm25 = max(float(np.max(bm25_scores)), 0.0)

    fused: list[dict[str, Any]] = []
    for idx, doc in enumerate(documents):
        rrf = (
            semantic_weight / (rrf_k + sem_ranks[idx])
            + bm25_weight / (rrf_k + bm25_ranks[idx])
        )
        sem_pct = round(max(0.0, min(100.0, float(semantic_scores[idx]) * 100)), 1)
        bm25_pct = (
            round((max(0.0, float(bm25_scores[idx])) / max_bm25) * 100, 1)
            if max_bm25 > 0
            else 0.0
        )

        fused.append(
            {
                "filename": doc["filename"],
                "rrf_score": round(rrf, 6),
                "semantic_score": sem_pct,
                "bm25_score": bm25_pct,
                "text": doc["text"],
                "_rrf": rrf,
            }
        )

    fused.sort(key=lambda item: (item["_rrf"], item["semantic_score"]), reverse=True)

    k = min(top_k, len(fused))
    shortlisted = fused[:k]
    for rank, item in enumerate(shortlisted, start=1):
        item["rank"] = rank
        item.pop("_rrf", None)

    return shortlisted, skipped