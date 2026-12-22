from functools import lru_cache
import re
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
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


def shortlist_resumes(
    uploaded_files: list[Any],
    job_description: str,
    top_k: int = 5,
    semantic_weight: float = 0.5,
    rrf_k: int = 60,
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Rank uploaded PDF resumes against a job description using Hybrid Search:
    FAISS cosine similarity + BM25 keyword matching fused via Reciprocal Rank Fusion (RRF).
    """
    documents: list[dict[str, str]] = []
    skipped: list[str] = []

    for uploaded_file in uploaded_files:
        uploaded_file.seek(0)
        text = extract_resume_text(uploaded_file)
        if text:
            documents.append({"filename": uploaded_file.name, "text": text})
        else:
            skipped.append(uploaded_file.name)

    if not documents:
        return [], skipped

    resume_texts = [doc["text"] for doc in documents]

    # 1. Semantic scores via FAISS (cosine similarity)
    embedder = _get_embedder()
    resume_vectors = embedder.encode(
        resume_texts,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype("float32")
    jd_vector = embedder.encode(
        [job_description],
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype("float32")

    faiss.normalize_L2(resume_vectors)
    faiss.normalize_L2(jd_vector)

    index = faiss.IndexFlatIP(resume_vectors.shape[1])
    index.add(resume_vectors)

    raw_scores, raw_indices = index.search(jd_vector, len(documents))
    semantic_scores = np.zeros(len(documents), dtype="float32")
    for score, idx in zip(raw_scores[0], raw_indices[0]):
        semantic_scores[int(idx)] = float(score)

    # 2. Keyword scores via BM25
    bm25 = BM25Okapi([_tokenize(t) for t in resume_texts])
    bm25_scores = np.array(bm25.get_scores(_tokenize(job_description)), dtype="float32")

    # 3. Reciprocal Rank Fusion (RRF)
    sem_ranks = {int(i): r for r, i in enumerate(np.argsort(-semantic_scores), start=1)}
    bm25_ranks = {int(i): r for r, i in enumerate(np.argsort(-bm25_scores), start=1)}
    bm25_weight = 1.0 - semantic_weight
    max_rrf = 1.0 / (rrf_k + 1)
    max_bm25 = float(np.max(bm25_scores)) or 1.0

    fused: list[dict[str, Any]] = []
    for idx, doc in enumerate(documents):
        rrf = (
            semantic_weight / (rrf_k + sem_ranks[idx])
            + bm25_weight / (rrf_k + bm25_ranks[idx])
        )
        hybrid_pct = round((rrf / max_rrf) * 100, 1)
        sem_pct = round(max(0.0, min(100.0, float(semantic_scores[idx]) * 100)), 1)
        bm25_pct = round(max(0.0, float(bm25_scores[idx]) / max_bm25) * 100, 1)

        fused.append(
            {
                "filename": doc["filename"],
                "similarity": hybrid_pct,       # backwards-compatible with existing app.py
                "hybrid_score": hybrid_pct,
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