"""Unit and integration tests for Phase 1 modular pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from eval.replay_benchmark import (
    make_synthetic_dataset,
    match_topics_hungarian,
    run_replay_benchmark,
)
from src.embedder import HashingEmbedder, l2_normalize
from src.preprocess import format_email
from src.router import IncrementalTopicRouter
from src.slm import KeywordFallbackNamer, LlamaCppNamer
from src.store import SQLiteStateStore


def test_format_email_structured():
    out = format_email(
        body="  Please pay   invoice #42. \n Thanks! ",
        subject="Invoice #42 Due",
        sender="billing@acme.com",
    )
    assert out == "Subject: Invoice #42 Due\nFrom: acme.com\nBody: Please pay invoice #42. Thanks!"


def test_hashing_embedder_is_l2_normalized():
    emb = HashingEmbedder(n_features=128)
    vecs = emb.encode(["invoice payment due", "weekly sync meeting"])
    norms = np.linalg.norm(vecs, axis=1)
    assert vecs.shape == (2, 128)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_llama_cpp_namer_uses_chat_completion_json():
    class FakeLlama:
        def __init__(self):
            self.called_with = None

        def create_chat_completion(self, messages, temperature, max_tokens, response_format):
            self.called_with = {
                "messages": messages,
                "temperature": temperature,
                "response_format": response_format,
            }
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "label": "Vendor Invoices",
                                    "description": "Bills and payment follow-ups from vendors.",
                                }
                            )
                        }
                    }
                ]
            }

    fake = FakeLlama()
    namer = LlamaCppNamer(fake)
    result = namer.name_cluster(["Invoice #1 attached", "Payment reminder for invoice #2"])
    assert result["label"] == "Vendor Invoices"
    assert "Vendors" in result["description"] or "vendors" in result["description"]
    assert fake.called_with["temperature"] == 0.0
    assert fake.called_with["response_format"] == {"type": "json_object"}
    assert fake.called_with["messages"][0]["role"] == "system"


def test_sqlite_persistence_and_idempotency(tmp_path: Path):
    db_path = str(tmp_path / "state.db")
    embedder = HashingEmbedder(n_features=128)
    docs = [
        "Invoice 101 attached for payment",
        "Invoice 102 payment reminder due",
        "Weekly team meeting calendar invite",
        "Reschedule project sync meeting",
    ]
    topics = [0, 0, 1, 1]
    embs = embedder.encode(docs)

    store1 = SQLiteStateStore(db_path)
    router1 = IncrementalTopicRouter(
        embedder=embedder,
        namer=KeywordFallbackNamer(),
        store=store1,
        tau_assign=0.25,
        tau_cluster=0.25,
        buffer_promote_n=3,
    )
    router1.initialize_from_assignments(docs, embs, topics)

    first = router1.process_email("Invoice 103 payment reminder", email_id="msg-1")
    dup = router1.process_email("Invoice 103 payment reminder", email_id="msg-1")
    assert first["action"] == "assigned"
    assert first["topic_id"] == 0
    assert dup["action"] == "duplicate"
    assert dup["topic_id"] == 0
    store1.close()

    # Reload from disk and verify state survived intact
    store2 = SQLiteStateStore(db_path)
    router2 = IncrementalTopicRouter(
        embedder=embedder,
        namer=KeywordFallbackNamer(),
        store=store2,
        tau_assign=0.25,
    )
    assert router2.counts[0] == 3
    assert router2.counts[1] == 2
    assert router2.store.get_processed_email("msg-1") is not None
    store2.close()


def test_clone_in_memory_does_not_mutate_source():
    embedder = HashingEmbedder(n_features=128)
    docs = ["Invoice 101 attached", "Weekly meeting invite"]
    router = IncrementalTopicRouter(embedder=embedder, tau_assign=0.95, buffer_promote_n=5)
    router.initialize_from_assignments(docs, embedder.encode(docs), [0, 1])

    clone = router.clone_in_memory(buffer_promote_n=2)
    clone.process_email("Unrelated travel hotel flight voucher")
    assert len(clone.outlier_buffer) == 1
    assert len(router.outlier_buffer) == 0


def test_match_topics_hungarian_handles_permuted_ids():
    true_labels = ["Project Updates", "Project Updates", "Marketing", "Marketing", "Meetings"]
    # Intentionally shuffled numeric IDs (the exact scenario that broke Cell 52)
    pred_ids = [10, 10, 4, 4, 2]
    mapping = match_topics_hungarian(true_labels, pred_ids)
    assert mapping == {10: "Project Updates", 4: "Marketing", 2: "Meetings"}


def test_replay_benchmark_smoke():
    df, novel_labels = make_synthetic_dataset()
    embedder = HashingEmbedder(n_features=256)
    report = run_replay_benchmark(
        df=df,
        novel_labels=novel_labels,
        embedder=embedder,
        tau_assign=0.35,
        tau_cluster=0.25,
        buffer_promote_n=4,
    )
    assert report["n_init_emails"] > 0
    assert report["n_stream_known"] > 0
    assert report["n_stream_novel"] > 0
    assert report["existing_group_f1"] > 0.7
    assert "latency_p95_ms" in report
