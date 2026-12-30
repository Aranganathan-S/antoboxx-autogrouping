"""Local SLM wrapper for naming topics (and later verifying borderline emails).

Uses `llama_cpp.Llama.create_chat_completion` with strict JSON formatting
when a real GGUF model is provided, replacing the raw `Q: ... A:` completion
from the notebook that produced broken titles like "Team Task 6 Title".
Also provides `KeywordFallbackNamer` for fast offline tests without a GGUF file.
"""

from __future__ import annotations

import json
import random
from typing import Protocol, Sequence

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


def extract_top_keywords(texts: Sequence[str], max_keywords: int = 8) -> list[str]:
    """Extract top non-stopword terms from a collection of texts."""
    if not texts:
        return ["general"]
    vectorizer = CountVectorizer(stop_words="english", max_features=max(max_keywords, 10))
    try:
        term_matrix = vectorizer.fit_transform(list(texts))
        term_freqs = np.asarray(term_matrix.sum(axis=0)).ravel()
        vocab = vectorizer.get_feature_names_out()
        order = term_freqs.argsort()[::-1][:max_keywords]
        return [str(vocab[i]) for i in order]
    except ValueError:
        return ["general"]


class TopicNamer(Protocol):
    """Protocol for naming a cluster of emails."""

    def name_cluster(self, texts: Sequence[str], keywords: Sequence[str] | None = None) -> dict[str, str]:
        """Return `{"label": ..., "description": ...}` for a cluster."""
        ...


class KeywordFallbackNamer:
    """Deterministic keyword-based namer used in unit tests and CPU smoke runs."""

    def name_cluster(self, texts: Sequence[str], keywords: Sequence[str] | None = None) -> dict[str, str]:
        kws = list(keywords) if keywords else extract_top_keywords(texts, max_keywords=3)
        label = " ".join(k.capitalize() for k in kws[:3]) or "General"
        return {
            "label": label,
            "description": f"Emails related to {', '.join(kws[:5])}.",
        }


class LlamaCppNamer:
    """Local GGUF SLM namer via `llama-cpp-python` chat completions."""

    def __init__(self, llm, max_sample_docs: int = 3, max_doc_chars: int = 200):
        self.llm = llm
        self.max_sample_docs = max_sample_docs
        self.max_doc_chars = max_doc_chars

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "bartowski/Qwen2.5-1.5B-Instruct-GGUF",
        filename: str = "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        n_ctx: int = 2048,
        n_gpu_layers: int = -1,
    ) -> "LlamaCppNamer":
        from llama_cpp import Llama

        llm = Llama.from_pretrained(
            repo_id=repo_id,
            filename=filename,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
        )
        return cls(llm)

    def name_cluster(self, texts: Sequence[str], keywords: Sequence[str] | None = None) -> dict[str, str]:
        kws = list(keywords) if keywords else extract_top_keywords(texts, max_keywords=8)
        kw_str = ", ".join(kws[:8])

        sample_size = min(len(texts), self.max_sample_docs)
        sampled = random.sample(list(texts), sample_size) if sample_size > 0 else []
        examples = "\n".join(f"- {doc[:self.max_doc_chars]}" for doc in sampled)

        messages = [
            {
                "role": "system",
                "content": (
                    "You name email inbox groups. Respond ONLY with a JSON object "
                    'containing two keys: "label" (concise 2-4 word title) and '
                    '"description" (one short sentence describing what belongs in this group).'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Keywords: {kw_str}\n"
                    f"Example emails:\n{examples}\n\n"
                    "Return the JSON label and description."
                ),
            },
        ]

        try:
            response = self.llm.create_chat_completion(
                messages=messages,
                temperature=0.0,
                max_tokens=80,
                response_format={"type": "json_object"},
            )
            content = response["choices"][0]["message"]["content"].strip()
            parsed = json.loads(content)
            label = str(parsed.get("label", "")).strip()
            description = str(parsed.get("description", "")).strip()
            if label:
                return {"label": label, "description": description}
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
            pass

        # Safe fallback so a malformed model response never corrupts cluster metadata.
        return KeywordFallbackNamer().name_cluster(texts, keywords=kws)
