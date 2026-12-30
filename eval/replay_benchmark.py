"""Chronological replay benchmark for Antboxx AI email autogrouping.

Replaces the notebook's fragile eval cells (hardcoded stale topic IDs in Cell 52
and 3-email leave-one-out centroids in Cell 43) with:
1. A chronological split: initial inbox (first 60% of known groups) -> static seed;
   incoming stream (last 40% of known groups + held-out novel groups) -> online router.
2. Automatic content-based matching between router topic IDs and ground-truth labels
   using the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`).
3. Production KPIs:
   - Existing-Group Precision / Recall / F1
   - False-Absorption Rate (% of novel emails wrongly assigned to an existing topic)
   - New-Cluster ARI, NMI, V-Measure, and mean purity
   - Mean and p95 per-email routing latency (ms)

Usage:
    python -m eval.replay_benchmark                 # runs on built-in synthetic smoke dataset
    python -m eval.replay_benchmark --data path.jsonl --novel-labels "Travel,Legal"
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, v_measure_score

from src.embedder import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from src.preprocess import format_email
from src.router import IncrementalTopicRouter
from src.slm import KeywordFallbackNamer


def load_jsonl_dataset(path: str) -> pd.DataFrame:
    """Load a JSONL dataset into a standardized DataFrame.

    Accepts `input` or `text` (plus optional `subject`, `sender`, `timestamp`,
    and `label` / `ground_truth_label` / `cluster_id`).
    """
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            body = row.get("text") or row.get("input") or ""
            label = (
                row.get("label")
                or row.get("ground_truth_label")
                or row.get("cluster_id")
            )
            if label is None:
                raise ValueError(f"Row {idx} is missing a label/ground_truth_label/cluster_id field.")
            records.append(
                {
                    "email_id": str(row.get("email_id", f"email_{idx}")),
                    "timestamp": row.get("timestamp", idx),
                    "text": format_email(
                        body=body,
                        subject=row.get("subject"),
                        sender=row.get("sender"),
                    ),
                    "label": str(label),
                }
            )
    df = pd.DataFrame(records)
    return df.sort_values("timestamp").reset_index(drop=True)


def make_synthetic_dataset() -> tuple[pd.DataFrame, list[str]]:
    """Small deterministic inbox dataset for smoke-testing Phase 1 without real data."""
    templates: dict[str, list[str]] = {
        "Billing & Invoices": [
            "Invoice #{i} is attached for payment due at the end of the month.",
            "Please review the billing statement and settle invoice #{i} via wire transfer.",
            "Payment reminder: overdue balance on invoice #{i} from accounts receivable.",
            "Updated invoice #{i} reflecting the revised subscription billing total.",
        ],
        "Meeting Scheduling": [
            "Can we reschedule our weekly sync meeting to Thursday afternoon?",
            "Please confirm your calendar availability for the project kickoff meeting.",
            "Sending a calendar invite for tomorrow's 1:1 meeting and agenda review.",
            "Let's move the team standup meeting back by thirty minutes today.",
        ],
        "Security Alerts": [
            "Automated security alert: new login detected on your account from unknown device.",
            "Password reset requested for your corporate account. Verify immediately.",
            "Security notice: two-factor authentication settings were updated on your account.",
            "Suspicious sign-in attempt blocked by firewall security policy.",
        ],
        "Shipment Logistics": [
            "Shipment #{i} has cleared customs and is scheduled for warehouse delivery.",
            "Tracking update: courier picked up freight shipment #{i} from the supplier.",
            "Please confirm receipt of shipment #{i} with the logistics team today.",
            "Delivery delay alert for pallet shipment #{i} due to carrier routing.",
        ],
        # Held-out novel topics (never seen during initial static fit)
        "Travel Bookings": [
            "Flight confirmation for your upcoming hotel and airline itinerary #{i}.",
            "Your boarding pass and hotel reservation voucher #{i} are ready.",
            "Travel expense receipt for airport taxi and round-trip flight booking #{i}.",
            "Reminder: check in opens tomorrow for your hotel stay and flight #{i}.",
        ],
        "Job Applications": [
            "Attached is my resume and portfolio applying for the engineering role #{i}.",
            "Thank you for interviewing our candidate for the senior developer position #{i}.",
            "Recruiting update: shortlist of job applicants ready for hiring panel #{i}.",
            "Candidate resume submission for the open internship application #{i}.",
        ],
    }
    novel_labels = ["Travel Bookings", "Job Applications"]
    rows: list[dict[str, Any]] = []
    ts = 0
    for round_idx in range(10):
        for label, tmpls in templates.items():
            # Place novel topics later in the timeline to mimic emerging inbox groups
            if label in novel_labels and round_idx < 5:
                continue
            body = tmpls[round_idx % len(tmpls)].format(i=100 + ts)
            rows.append(
                {
                    "email_id": f"syn_{ts}",
                    "timestamp": ts,
                    "text": body,
                    "label": label,
                }
            )
            ts += 1
    return pd.DataFrame(rows), novel_labels


def match_topics_hungarian(
    true_labels: list[str],
    pred_topic_ids: list[int],
) -> dict[int, str]:
    """Map numeric router topic IDs -> ground-truth label by max content overlap."""
    unique_true = sorted(set(true_labels))
    unique_pred = sorted(set(pred_topic_ids))
    if not unique_true or not unique_pred:
        return {}

    true_idx = {lbl: i for i, lbl in enumerate(unique_true)}
    pred_idx = {tid: j for j, tid in enumerate(unique_pred)}
    counts = np.zeros((len(unique_true), len(unique_pred)), dtype=int)

    for t, p in zip(true_labels, pred_topic_ids):
        counts[true_idx[t], pred_idx[p]] += 1

    row_ind, col_ind = linear_sum_assignment(-counts)
    mapping: dict[int, str] = {}
    for r, c in zip(row_ind, col_ind):
        if counts[r, c] > 0:
            mapping[unique_pred[c]] = unique_true[r]
    return mapping


def run_replay_benchmark(
    df: pd.DataFrame,
    novel_labels: list[str],
    embedder: Embedder,
    init_fraction: float = 0.6,
    tau_assign: float = 0.49,
    tau_cluster: float = 0.30,
    buffer_promote_n: int = 4,
) -> dict[str, Any]:
    """Run chronological seed -> online replay evaluation and return KPI dict."""
    novel_set = set(novel_labels)
    known_df = df[~df["label"].isin(novel_set)].sort_values("timestamp").reset_index(drop=True)
    novel_df = df[df["label"].isin(novel_set)].sort_values("timestamp").reset_index(drop=True)

    # Split known groups chronologically (per-label so every known group seeds the router)
    init_parts, stream_known_parts = [], []
    for _, grp in known_df.groupby("label", sort=True):
        cutoff = max(1, int(len(grp) * init_fraction))
        init_parts.append(grp.iloc[:cutoff])
        stream_known_parts.append(grp.iloc[cutoff:])

    init_df = pd.concat(init_parts).sort_values("timestamp").reset_index(drop=True)
    stream_df = (
        pd.concat(stream_known_parts + [novel_df])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Seed router using initial inbox assignments
    label_to_tid = {lbl: i for i, lbl in enumerate(sorted(init_df["label"].unique()))}
    init_topics = [label_to_tid[lbl] for lbl in init_df["label"]]
    init_texts = init_df["text"].tolist()
    init_embs = embedder.encode(init_texts)

    router = IncrementalTopicRouter(
        embedder=embedder,
        namer=KeywordFallbackNamer(),
        tau_assign=tau_assign,
        tau_cluster=tau_cluster,
        buffer_promote_n=buffer_promote_n,
    )
    router.initialize_from_assignments(
        documents=init_texts,
        embeddings=init_embs,
        topics=init_topics,
    )

    # Content-based mapping from initial topic_id -> true label (never hardcoded)
    init_topic_to_label = match_topics_hungarian(init_df["label"].tolist(), init_topics)
    initial_topic_ids = set(init_topic_to_label.keys())

    # Stream incoming emails through an isolated clone
    eval_router = router.clone_in_memory(buffer_promote_n=buffer_promote_n)
    latencies_ms: list[float] = []
    stream_records: list[dict[str, Any]] = []

    for _, row in stream_df.iterrows():
        t0 = time.perf_counter()
        result = eval_router.process_email(row["text"], email_id=row["email_id"])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        stream_records.append(
            {
                "email_id": row["email_id"],
                "true_label": row["label"],
                "is_novel": row["label"] in novel_set,
                "action": result["action"],
                "pred_topic_id": result.get("topic_id"),
                "similarity": result.get("similarity"),
            }
        )

    res_df = pd.DataFrame(stream_records)

    # 1. Existing-group metrics (macro P/R/F1 across known labels)
    known_res = res_df[~res_df["is_novel"]]
    f1s, precs, recs = [], [], []
    for lbl in sorted(known_df["label"].unique()):
        tp = int(
            (
                (res_df["true_label"] == lbl)
                & (res_df["action"] == "assigned")
                & (res_df["pred_topic_id"].map(init_topic_to_label) == lbl)
            ).sum()
        )
        fp = int(
            (
                (res_df["true_label"] != lbl)
                & (res_df["action"] == "assigned")
                & (res_df["pred_topic_id"].map(init_topic_to_label) == lbl)
            ).sum()
        )
        fn = int((res_df["true_label"] == lbl).sum()) - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)

    # 2. False-absorption rate on novel emails
    novel_res = res_df[res_df["is_novel"]]
    if len(novel_res) > 0:
        wrongly_absorbed = int(
            (
                (novel_res["action"] == "assigned")
                & (novel_res["pred_topic_id"].isin(initial_topic_ids))
            ).sum()
        )
        false_absorption_rate = wrongly_absorbed / len(novel_res)
    else:
        false_absorption_rate = 0.0

    # 3. New-cluster formation quality on novel emails
    if len(novel_res) > 0:
        novel_preds = [
            f"{row.action}_{row.pred_topic_id}" if row.pred_topic_id is not None else "buffered"
            for row in novel_res.itertuples()
        ]
        novel_ari = float(adjusted_rand_score(novel_res["true_label"], novel_preds))
        novel_nmi = float(normalized_mutual_info_score(novel_res["true_label"], novel_preds))
        novel_v_measure = float(v_measure_score(novel_res["true_label"], novel_preds))
        promoted_novel = novel_res[novel_res["action"] == "new_cluster"]
        if len(promoted_novel) > 0:
            purities = [
                grp["true_label"].value_counts(normalize=True).iloc[0]
                for _, grp in promoted_novel.groupby("pred_topic_id")
            ]
            novel_purity = float(np.mean(purities))
        else:
            novel_purity = 0.0
    else:
        novel_ari = novel_nmi = novel_v_measure = novel_purity = 0.0

    return {
        "n_init_emails": int(len(init_df)),
        "n_stream_known": int(len(known_res)),
        "n_stream_novel": int(len(novel_res)),
        "existing_group_precision": float(np.mean(precs)) if precs else 0.0,
        "existing_group_recall": float(np.mean(recs)) if recs else 0.0,
        "existing_group_f1": float(np.mean(f1s)) if f1s else 0.0,
        "false_absorption_rate": float(false_absorption_rate),
        "new_cluster_ari": novel_ari,
        "new_cluster_nmi": novel_nmi,
        "new_cluster_v_measure": novel_v_measure,
        "new_cluster_purity": novel_purity,
        "latency_mean_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "latency_p95_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "topic_id_mapping": init_topic_to_label,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run chronological email autogrouping replay benchmark.")
    parser.add_argument("--data", type=str, default=None, help="Path to JSONL dataset.")
    parser.add_argument(
        "--novel-labels",
        type=str,
        default="",
        help="Comma-separated labels held out to simulate novel emerging groups.",
    )
    parser.add_argument(
        "--embedder",
        choices=["hashing", "sentence-transformers"],
        default="hashing",
        help="Embedding backend (default: hashing for fast zero-download smoke tests).",
    )
    parser.add_argument("--model", type=str, default="all-MiniLM-L6-v2", help="SentenceTransformer model name.")
    parser.add_argument("--tau-assign", type=float, default=0.49)
    parser.add_argument("--tau-cluster", type=float, default=0.30)
    parser.add_argument("--buffer-promote-n", type=int, default=4)
    args = parser.parse_args()

    if args.data:
        df = load_jsonl_dataset(args.data)
        novel_labels = [x.strip() for x in args.novel_labels.split(",") if x.strip()]
    else:
        df, novel_labels = make_synthetic_dataset()
        print("No --data provided; running on built-in synthetic smoke dataset.")

    embedder: Embedder = (
        HashingEmbedder() if args.embedder == "hashing" else SentenceTransformerEmbedder(args.model)
    )
    report = run_replay_benchmark(
        df=df,
        novel_labels=novel_labels,
        embedder=embedder,
        tau_assign=args.tau_assign,
        tau_cluster=args.tau_cluster,
        buffer_promote_n=args.buffer_promote_n,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
