"""Incremental online topic router backed by SQLite state storage.

This is the clean, modular Phase 1 extraction of `IncrementalTopicRouter` from
the Colab notebook. It preserves the baseline routing behavior while fixing:
- Persistence: SQLite (`SQLiteStateStore`) with WAL mode instead of `pickle`.
- Idempotency: duplicate `email_id`s return their previous result safely.
- Naming: delegates to `TopicNamer` (`LlamaCppNamer` uses chat completions + JSON).
- Evaluation safety: `clone_in_memory()` produces an isolated throwaway copy.

Note: Algorithmic upgrades (email cleaning, stronger embedder, 3-zone SLM verifier,
and replacing single-linkage buffer promotion) are scheduled for Phases 2–4 so
the Phase 1 replay benchmark establishes an honest baseline first.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .bootstrap import build_initial_topics
from .embedder import Embedder, l2_normalize
from .slm import KeywordFallbackNamer, TopicNamer
from .store import SQLiteStateStore


class IncrementalTopicRouter:
    """Online email router using cosine similarity against per-topic centroids."""

    def __init__(
        self,
        embedder: Embedder,
        namer: Optional[TopicNamer] = None,
        store: Optional[SQLiteStateStore] = None,
        tau_assign: float = 0.49,
        tau_cluster: float = 0.30,
        buffer_promote_n: int = 10,
        max_docs_per_cluster: int = 50,
    ):
        self.embedder = embedder
        self.namer: TopicNamer = namer or KeywordFallbackNamer()
        self.store: SQLiteStateStore = store or SQLiteStateStore(":memory:")
        self.tau_assign = float(tau_assign)
        self.tau_cluster = float(tau_cluster)
        self.buffer_promote_n = int(buffer_promote_n)
        self.max_docs_per_cluster = int(max_docs_per_cluster)

        self.centroids: dict[int, np.ndarray] = {}
        self.counts: dict[int, int] = {}
        self.labels: dict[int, str] = {}
        self.descriptions: dict[int, str] = {}
        self.cluster_docs: dict[int, list[str]] = {}
        self.outlier_buffer: list[dict[str, Any]] = []

        self._load_from_store()

    # ------------------------------------------------------------------ #
    # State synchronization
    # ------------------------------------------------------------------ #
    def _load_from_store(self) -> None:
        self.centroids, self.counts, self.labels, self.descriptions = self.store.load_topics()
        self.cluster_docs = self.store.load_cluster_docs()
        self.outlier_buffer = self.store.load_buffer()

        saved_tau_assign = self.store.get_meta("tau_assign")
        saved_tau_cluster = self.store.get_meta("tau_cluster")
        saved_promote_n = self.store.get_meta("buffer_promote_n")

        if saved_tau_assign is None:
            self._persist_thresholds()
        else:
            saved = (float(saved_tau_assign), float(saved_tau_cluster), int(saved_promote_n))
            active = (self.tau_assign, self.tau_cluster, self.buffer_promote_n)
            if saved != active:
                # Keep explicit constructor thresholds active and update metadata so state stays clear.
                self._persist_thresholds()

    def _persist_thresholds(self) -> None:
        self.store.set_meta("tau_assign", self.tau_assign)
        self.store.set_meta("tau_cluster", self.tau_cluster)
        self.store.set_meta("buffer_promote_n", self.buffer_promote_n)

    def update_thresholds(
        self,
        tau_assign: Optional[float] = None,
        tau_cluster: Optional[float] = None,
        buffer_promote_n: Optional[int] = None,
    ) -> None:
        """Explicitly update and persist routing thresholds."""
        if tau_assign is not None:
            self.tau_assign = float(tau_assign)
        if tau_cluster is not None:
            self.tau_cluster = float(tau_cluster)
        if buffer_promote_n is not None:
            self.buffer_promote_n = int(buffer_promote_n)
        self._persist_thresholds()

    # ------------------------------------------------------------------ #
    # Initialization & cloning
    # ------------------------------------------------------------------ #
    def initialize_from_assignments(
        self,
        documents: Sequence[str],
        embeddings: np.ndarray,
        topics: Sequence[int],
        topic_model=None,
    ) -> None:
        """Seed router state from static cluster assignments (e.g. BERTopic)."""
        payloads = build_initial_topics(
            documents=documents,
            embeddings=embeddings,
            topics=topics,
            namer=self.namer,
            max_docs_per_cluster=self.max_docs_per_cluster,
            topic_model=topic_model,
        )

        self.centroids.clear()
        self.counts.clear()
        self.labels.clear()
        self.descriptions.clear()
        self.cluster_docs.clear()
        self.outlier_buffer.clear()
        self.store.clear_buffer()

        max_tid = -1
        for p in payloads:
            tid = p["topic_id"]
            max_tid = max(max_tid, tid)
            self.centroids[tid] = p["centroid"]
            self.counts[tid] = p["count"]
            self.labels[tid] = p["label"]
            self.descriptions[tid] = p["description"]
            self.cluster_docs[tid] = list(p["docs"])

            self.store.upsert_topic(
                topic_id=tid,
                label=p["label"],
                description=p["description"],
                count=p["count"],
                centroid=p["centroid"],
            )
            for doc in p["docs"]:
                self.store.add_cluster_doc(tid, doc, self.max_docs_per_cluster)

        self.store.set_meta("next_topic_id", max_tid + 1)
        self._persist_thresholds()

    def clone_in_memory(
        self,
        buffer_promote_n: Optional[int] = None,
        clear_buffer: bool = True,
    ) -> "IncrementalTopicRouter":
        """Create an isolated in-memory copy for safe evaluation simulations."""
        clone_store = SQLiteStateStore(":memory:")
        max_tid = max(self.centroids.keys(), default=-1)
        for tid, centroid in self.centroids.items():
            clone_store.upsert_topic(
                topic_id=tid,
                label=self.labels[tid],
                description=self.descriptions.get(tid, ""),
                count=self.counts[tid],
                centroid=centroid.copy(),
            )
            for doc in self.cluster_docs.get(tid, []):
                clone_store.add_cluster_doc(tid, doc, self.max_docs_per_cluster)
        clone_store.set_meta("next_topic_id", max_tid + 1)

        if not clear_buffer:
            for item in self.outlier_buffer:
                clone_store.add_buffered_email(
                    text=item["text"],
                    embedding=item["embedding"].copy(),
                    email_id=item.get("email_id"),
                )

        return IncrementalTopicRouter(
            embedder=self.embedder,
            namer=self.namer,
            store=clone_store,
            tau_assign=self.tau_assign,
            tau_cluster=self.tau_cluster,
            buffer_promote_n=self.buffer_promote_n if buffer_promote_n is None else buffer_promote_n,
            max_docs_per_cluster=self.max_docs_per_cluster,
        )

    # ------------------------------------------------------------------ #
    # Core online routing
    # ------------------------------------------------------------------ #
    def score_embedding(self, embedding: np.ndarray) -> tuple[Optional[int], float]:
        """Return `(best_topic_id, best_similarity)` against current centroids."""
        if not self.centroids:
            return None, -1.0
        emb = l2_normalize(embedding)
        topic_ids = list(self.centroids.keys())
        centroid_matrix = np.stack([self.centroids[t] for t in topic_ids])
        sims = cosine_similarity(emb.reshape(1, -1), centroid_matrix)[0]
        best_idx = int(np.argmax(sims))
        return topic_ids[best_idx], float(sims[best_idx])

    def process_email(self, text: str, email_id: Optional[str] = None) -> dict[str, Any]:
        """Route a single incoming email and persist the state transition."""
        if email_id is not None:
            existing = self.store.get_processed_email(email_id)
            if existing is not None:
                return {
                    "action": "duplicate",
                    "previous_action": existing["action"],
                    "topic_id": existing["topic_id"],
                    "similarity": existing["similarity"],
                }

        embedding = self.embedder.encode([text])[0]
        best_topic_id, best_sim = self.score_embedding(embedding)

        if best_topic_id is not None and best_sim >= self.tau_assign:
            self._assign_to_cluster(best_topic_id, text, embedding)
            result: dict[str, Any] = {
                "action": "assigned",
                "topic_id": best_topic_id,
                "label": self.labels[best_topic_id],
                "similarity": best_sim,
            }
            if email_id is not None:
                self.store.record_processed_email(email_id, "assigned", best_topic_id, best_sim)
        else:
            row_id = self.store.add_buffered_email(text=text, embedding=embedding, email_id=email_id)
            self.outlier_buffer.append(
                {"id": row_id, "email_id": email_id, "text": text, "embedding": embedding}
            )
            result = {
                "action": "buffered",
                "buffer_size": len(self.outlier_buffer),
                "best_topic_id": best_topic_id,
                "similarity": best_sim,
            }

            if len(self.outlier_buffer) >= self.buffer_promote_n:
                promoted = self._check_and_promote_buffer()
                if promoted is not None:
                    result = promoted

            if email_id is not None:
                self.store.record_processed_email(
                    email_id,
                    result["action"],
                    result.get("topic_id"),
                    best_sim,
                )

        return result

    def _assign_to_cluster(self, topic_id: int, text: str, embedding: np.ndarray) -> None:
        n = self.counts[topic_id]
        old_centroid = self.centroids[topic_id]
        new_centroid = l2_normalize((n * old_centroid + embedding) / (n + 1))

        self.centroids[topic_id] = new_centroid
        self.counts[topic_id] = n + 1

        docs = self.cluster_docs.setdefault(topic_id, [])
        docs.append(text)
        if len(docs) > self.max_docs_per_cluster:
            self.cluster_docs[topic_id] = docs[-self.max_docs_per_cluster :]

        self.store.upsert_topic(
            topic_id=topic_id,
            label=self.labels[topic_id],
            description=self.descriptions.get(topic_id, ""),
            count=self.counts[topic_id],
            centroid=new_centroid,
        )
        self.store.add_cluster_doc(topic_id, text, self.max_docs_per_cluster)

    # ------------------------------------------------------------------ #
    # Baseline buffer promotion (Phase 4 replaces single-linkage chaining)
    # ------------------------------------------------------------------ #
    def _check_and_promote_buffer(self) -> Optional[dict[str, Any]]:
        n = len(self.outlier_buffer)
        embeddings = np.stack([item["embedding"] for item in self.outlier_buffer])
        sim_matrix = cosine_similarity(embeddings)

        adjacency = sim_matrix >= self.tau_cluster
        np.fill_diagonal(adjacency, False)

        component = self._largest_connected_component(adjacency, n)
        if len(component) < self.buffer_promote_n:
            return None

        component_set = set(component)
        member_items = [self.outlier_buffer[i] for i in component]
        new_topic_id = self._create_cluster(member_items)

        removed_ids = [item["id"] for item in member_items if "id" in item]
        self.store.delete_buffer_ids(removed_ids)
        self.outlier_buffer = [
            item for i, item in enumerate(self.outlier_buffer) if i not in component_set
        ]

        return {
            "action": "new_cluster",
            "topic_id": new_topic_id,
            "label": self.labels[new_topic_id],
            "members": len(member_items),
        }

    @staticmethod
    def _largest_connected_component(adjacency: np.ndarray, n: int) -> list[int]:
        visited = [False] * n
        best_component: list[int] = []
        for start in range(n):
            if visited[start]:
                continue
            stack, component = [start], []
            visited[start] = True
            while stack:
                node = stack.pop()
                component.append(node)
                for nb in np.where(adjacency[node])[0]:
                    if not visited[nb]:
                        visited[nb] = True
                        stack.append(int(nb))
            if len(component) > len(best_component):
                best_component = component
        return best_component

    def _create_cluster(self, member_items: list[dict[str, Any]]) -> int:
        topic_id = self.store.allocate_topic_id()
        embeddings = np.stack([item["embedding"] for item in member_items])
        texts = [item["text"] for item in member_items]

        centroid = l2_normalize(embeddings.mean(axis=0))
        meta = self.namer.name_cluster(texts)

        self.centroids[topic_id] = centroid
        self.counts[topic_id] = len(member_items)
        self.labels[topic_id] = meta["label"]
        self.descriptions[topic_id] = meta.get("description", "")
        self.cluster_docs[topic_id] = texts[: self.max_docs_per_cluster]

        self.store.upsert_topic(
            topic_id=topic_id,
            label=meta["label"],
            description=meta.get("description", ""),
            count=len(member_items),
            centroid=centroid,
        )
        for doc in self.cluster_docs[topic_id]:
            self.store.add_cluster_doc(topic_id, doc, self.max_docs_per_cluster)

        return topic_id

    def get_topic_info(self) -> pd.DataFrame:
        rows = [
            {
                "topic_id": tid,
                "label": self.labels[tid],
                "description": self.descriptions.get(tid, ""),
                "count": self.counts[tid],
            }
            for tid in sorted(self.centroids.keys())
        ]
        return pd.DataFrame(rows)
