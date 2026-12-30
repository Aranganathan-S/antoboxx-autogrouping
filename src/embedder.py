"""Embedding wrappers with guaranteed L2 normalization.

Provides:
- `SentenceTransformerEmbedder`: wraps any local SentenceTransformer model
  (e.g. `all-MiniLM-L6-v2` now, `BAAI/bge-base-en-v1.5` in Phase 2).
- `HashingEmbedder`: lightweight, deterministic local fallback using
  scikit-learn TF-IDF / HashingVectorizer for fast unit tests and CI
  without downloading multi-hundred-MB model weights.
"""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D float32 array along the last axis."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = np.linalg.norm(arr)
        return arr / norm if norm > 0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return arr / norms


class Embedder(Protocol):
    """Protocol implemented by all embedding backends."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a sequence of texts into L2-normalized float32 vectors."""
        ...


class SentenceTransformerEmbedder:
    """Local SentenceTransformer wrapper with L2 normalization."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        embs = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return l2_normalize(embs)


class HashingEmbedder:
    """Fast, deterministic bag-of-words embedder for tests and smoke runs.

    Uses scikit-learn's stateless `HashingVectorizer` so vectors stay in the
    exact same coordinate space across initial fit and online streaming.
    """

    def __init__(self, n_features: int = 384):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.n_features = n_features
        self._vectorizer = HashingVectorizer(
            n_features=n_features,
            stop_words="english",
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
        )

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.n_features), dtype=np.float32)
        mat = self._vectorizer.transform(list(texts)).toarray().astype(np.float32)
        return l2_normalize(mat)
