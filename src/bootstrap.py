"""Static bootstrap clustering layer (BERTopic wrapper + direct-label initializer).

Separates offline initial inbox discovery from the online `IncrementalTopicRouter`.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .embedder import Embedder, l2_normalize
from .slm import TopicNamer


def fit_bertopic_clusters(
    documents: Sequence[str],
    embeddings: np.ndarray,
    n_neighbors: int = 15,
    n_components: int = 5,
    min_cluster_size: int = 15,
    random_state: int = 42,
):
    """Fit the static BERTopic pipeline matching the original notebook settings.

    Heavy dependencies (`bertopic`, `umap-learn`, `hdbscan`) are imported lazily
    so Phase 1 core modules and tests run without downloading them.
    """
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    umap_model = UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        min_dist=0.0,
        metric="cosine",
        random_state=random_state,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    vectorizer_model = CountVectorizer(stop_words="english")

    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        verbose=False,
    )
    topics, probs = topic_model.fit_transform(list(documents), embeddings)
    return topic_model, np.asarray(topics, dtype=int), probs


def build_initial_topics(
    documents: Sequence[str],
    embeddings: np.ndarray,
    topics: Sequence[int],
    namer: TopicNamer,
    max_docs_per_cluster: int = 50,
    topic_model=None,
) -> list[dict]:
    """Convert cluster assignments (from BERTopic or pre-labeled data) into router payloads.

    Noise emails (`topic_id == -1`) are excluded.
    """
    topics_arr = np.asarray(topics, dtype=int)
    embs = l2_normalize(embeddings)
    unique_topics = sorted(t for t in set(topics_arr.tolist()) if t != -1)

    payloads: list[dict] = []
    for tid in unique_topics:
        mask = topics_arr == tid
        topic_embs = embs[mask]
        centroid = l2_normalize(topic_embs.mean(axis=0))
        topic_docs = [doc for doc, is_member in zip(documents, mask) if is_member]

        keywords: list[str] | None = None
        if topic_model is not None:
            raw_topic = topic_model.get_topic(tid)
            if raw_topic:
                keywords = [str(w) for w, _ in raw_topic[:8]]

        meta = namer.name_cluster(topic_docs, keywords=keywords)
        payloads.append(
            {
                "topic_id": int(tid),
                "label": meta["label"],
                "description": meta.get("description", ""),
                "count": int(mask.sum()),
                "centroid": centroid,
                "docs": topic_docs[:max_docs_per_cluster],
            }
        )
    return payloads


def bootstrap_from_bertopic(
    router,
    documents: Sequence[str],
    embedder: Embedder,
    min_cluster_size: int = 15,
    random_state: int = 42,
):
    """Convenience helper: embed documents, fit BERTopic, and seed the router."""
    embeddings = embedder.encode(documents)
    topic_model, topics, probs = fit_bertopic_clusters(
        documents,
        embeddings,
        min_cluster_size=min_cluster_size,
        random_state=random_state,
    )
    router.initialize_from_assignments(
        documents=documents,
        embeddings=embeddings,
        topics=topics,
        topic_model=topic_model,
    )
    return topic_model, topics, probs
