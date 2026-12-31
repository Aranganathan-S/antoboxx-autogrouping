# Antboxx AI — Local Online Email Autogrouping Plan (ML Architecture & Roadmap)

> **Source Prototype:** `Copy_of_Autogrouping_with_slm_layer_iteration_2_using_qwen_k_m.ipynb`  
> **Current Codebase Status:** Phase 1 complete (`phase1-refactor` branch, commit `2323ec5`). Ready for Phase 2.  
> **Constraint:** Fully local inference (no external cloud LLM or embedding APIs).

---

## Table of Contents
1. [Problem Definition & ML Objectives](#1-problem-definition--ml-objectives)
2. [Deep Audit of Bugs in the Previous Notebook Approach](#2-deep-audit-of-bugs-in-the-previous-notebook-approach)
3. [Deep Audit of Architectural & ML Bottlenecks](#3-deep-audit-of-architectural--ml-bottlenecks)
4. [Summary Diagnostic Table (Observed Prototype Metrics)](#4-summary-diagnostic-table-observed-prototype-metrics)
5. [Target ML Architecture](#5-target-ml-architecture)
6. [Phase-by-Phase ML Plan](#6-phase-by-phase-ml-plan)
   - [Phase 1 — Modular ML Baseline & Trustworthy Replay Benchmark (Completed)](#phase-1--modular-ml-baseline--trustworthy-replay-benchmark-completed)
   - [Phase 2 — Text Preprocessing, Embedding Upgrade & SLM Prompting](#phase-2--text-preprocessing-embedding-upgrade--slm-prompting)
   - [Phase 3 — Multi-Prototype Representation & 3-Zone Routing Funnel](#phase-3--multi-prototype-representation--3-zone-routing-funnel)
   - [Phase 4 — Coherent New-Cluster Discovery, Consolidation & Feedback](#phase-4--coherent-new-cluster-discovery-consolidation--feedback)
7. [Evaluation Protocol & Target Metrics](#7-evaluation-protocol--target-metrics)
8. [Experiment Tracking Matrix](#8-experiment-tracking-matrix)
9. [ML Risks, Failure Modes & Mitigations](#9-ml-risks-failure-modes--mitigations)

---

## 1. Problem Definition & ML Objectives

The goal is to group incoming emails automatically in real time using **local AI models**:

1. **Static Bootstrap (Cold Start):** Given an initial inbox of historical emails, discover coherent topic groups and assign each a concise human-readable label and short description.
   - *Current static baseline:* `all-MiniLM-L6-v2` embeddings → `UMAP` (`n_neighbors=15`, `n_components=5`, `min_dist=0.0`, `metric='cosine'`) → `HDBSCAN` (`min_cluster_size=15`, `metric='euclidean'`, `cluster_selection_method='eom'`) → `CountVectorizer(stop_words='english')` → local Qwen naming.
   - *Static baseline observation:* Discovered **18 topics (`0`–`17`)** plus **258 noise emails (`-1`)**.
2. **Online Incremental Grouping (Streaming):** As each new email $x_t$ arrives:
   - **Known topic:** Assign $x_t$ to the correct existing group $g$ with high precision.
   - **Novel topic:** Hold $x_t$ in an ungrouped buffer without forcing it into an unrelated existing group.
   - **New-group emergence:** Once enough mutually similar ungrouped emails accumulate, form a new coherent group, name it accurately, and re-check remaining buffered emails against it.

---

## 2. Deep Audit of Bugs in the Previous Notebook Approach

These are **concrete implementation and evaluation bugs** in `Copy_of_Autogrouping_with_slm_layer_iteration_2_using_qwen_k_m.ipynb` that directly corrupted outputs and metrics.

### Bug 1: Stale Hardcoded Topic IDs in Overlap Evaluation (`Cell 52` vs. `Cell 39` & `Cell 45`)
- **Exact mechanism:** `UMAP` + `HDBSCAN` topic IDs (`0, 1, 2, ...`) are arbitrary integers that **change whenever the clustering run changes** (for instance, switching from a 17-topic run to an 18-topic run).
- **What the notebook did:**
  - `Cell 52` hardcoded:
    ```python
    confirmed_overlap_mapping = {
        13: 11,   # Project Updates -> Project Updates and Documentation
        6: 5,     # Marketing Campaigns -> Brand Update
        2: 2,     # Meeting Coordination -> Conference planning
    }
    ```
  - Yet in the live 18-topic run printed in `Cell 39`:
    - Topic `10` = `Project Updates and Tracking` (while Topic `11` is `Optimize Checkout Flow The keywords optimize, ...`)
    - Topic `4` = `Branding Campaign` (while Topic `5` is `Refund Process`)
    - Topic `2` = `Conference planning`
  - In `Cell 45`, the router **actually routed correctly**:
    - Eval cluster `13` (*Project Updates*) → Topic `10` (2/3 emails, similarities `0.601`, `0.624`).
    - Eval cluster `6` (*Marketing Campaigns*) → Topic `4` (1/3 emails, similarity `0.620`).
- **Observed consequence (`Cell 53`):** Both cluster `13` and cluster `6` were scored `0.000000` accuracy, dragging overlap accuracy down to **`0.222`** (only cluster `2`, whose ID happened not to shift, scored `0.667`).
- **Fix:** Never hardcode numeric topic IDs in evaluation. Match predicted topic IDs to ground-truth labels dynamically via **maximum content overlap (Hungarian algorithm)**.

---

### Bug 2: Single-Linkage Chaining in New-Cluster Promotion (`Cell 34`)
- **Exact mechanism:** In `IncrementalTopicRouter._check_and_promote_buffer`:
  ```python
  sim_matrix = cosine_similarity(embeddings)
  adjacency = sim_matrix >= self.tau_cluster   # tau_cluster = 0.30
  np.fill_diagonal(adjacency, False)
  component = self._largest_connected_component(adjacency, n)
  ```
- **Why this fails mathematically:** Finding connected components over a thresholded graph is **single-linkage clustering**. Two emails $A$ and $C$ are forced into the same cluster even if $\cos(A, C) = 0.05$, as long as there exists a chain $A - B_1 - B_2 - C$ where each adjacent pair reaches `0.30`.
- **Why `tau_cluster = 0.30` is far too loose for business emails:** Generic corporate vocabulary (*"please"*, *"update"*, *"review"*, *"team"*, *"attached"*, *"follow up"*) easily pushes unrelated emails above `0.30` cosine similarity in `all-MiniLM-L6-v2`.
- **Observed consequence:** Unrelated buffered emails snowballed into low-purity mega-clusters, producing **`Mean ARI = 0.035`** (essentially random) across 5 seeds in `Cell 47` (`ari` ranged `0.023`–`0.043`). Note also that `Mean NMI = 0.581` looked deceptively better only because NMI rewards coarse overlapping partitions when a single sweep creates arbitrary groups.
- **Additional flaw in the same method:**
  - It only pops **the single largest connected component** per trigger; if two distinct real topics reach threshold simultaneously, the second waits indefinitely.
  - Once a new cluster is created, **remaining buffered emails are never re-checked** against it.
  - There is **no TTL / expiration**, so one-off spam/noise emails accumulate forever and become "bridges" linking unrelated topics.

---

### Bug 3: Raw Completion Prompting on an Instruction-Tuned SLM (`Cells 29` & `34`)
- **Exact mechanism:** Both `FixedSLMRepresentation.extract_topics` (`Cell 29`) and `IncrementalTopicRouter._generate_cluster_name` (`Cell 34`) called:
  ```python
  prompt = (
      f"I have a topic described by these keywords: {keywords}.\n"
      f"Here are representative examples of text from this topic:\n- {sampled_docs_text}\n\n"
      f"Q: Based on the keywords and examples, what is a concise, 3-word title for this topic?\n"
      f"A:"
  )
  response = self.llm(prompt, max_tokens=15, stop=["\n"], echo=False)
  ```
- **Why this fails:** `Qwen2.5-1.5B-Instruct-Q4_K_M` was post-trained with Qwen's structured chat template (`system` / `user` / `assistant` roles and EOS markers). Feeding raw `"Q: ... A:"` text bypasses instruction alignment, so the model falls into base-text continuation mode (repeating prompt fragments, hallucinating list numbers, or drifting off topic) and then gets hard-truncated at `max_tokens=15`.
- **Observed consequence (actual notebook outputs):**
  - Static Topic `11` (`Cell 39`): `'Optimize Checkout Flow The keywords optimize, ...'`
  - Static Topic `14` (`Cell 39`): `'Inventory Count Discrepancies Update Manager Reports'`
  - Promoted `new_18` (`Cell 48`): `'Team Interview Candidates Resume Let Final Need'` (true: *Job Applications*)
  - Promoted `new_21` (`Cell 48`): `'Team Task 6 Title'` (true: *Billing + Project Management*, similarity `0.147`)
  - Promoted `new_22` (`Cell 48`): `'Update Feedback Calendar'` (true: *Customer Success*, similarity `0.160`)
  - Promoted `new_23` (`Cell 48`): `'Pricing Legal Team B 2 2 2 2 2'` (true: *Vendor Communications*, similarity `0.284`)
  - Promoted `topic_id=25` (`Cell 47`): `'Strategic Follow-Up Love'`
  - Overall mean label similarity (`Cell 48` / `Cell 49`): **`0.345`**.
- **Fix:** Use `create_chat_completion(...)` with an explicit system message, `temperature=0.0`, and structured JSON output (`response_format={"type": "json_object"}` returning `{"label": "...", "description": "..."}`) with a safe fallback parser.

---

### Bug 4: Statistically Biased Leave-One-Out Threshold Calibration (`Cell 43`)
- **Exact mechanism:** The evaluation dataset (`Cell 42`) had **90 emails across 30 clusters = exactly 3 emails per cluster** (ordered `short`, `medium`, `large`).
  - To compute the positive class (`label=1`), `Cell 43` dropped 1 email and computed `own_centroid = mean(remaining 2 emails)`.
  - To compute the negative class (`label=0`), it computed `best_other_sim = max(similarity to all 29 other 3-email centroids)`.
- **Why this fails mathematically:**
  1. **Small-$N$ variance:** Averaging 2 emails of very different lengths (`short` vs `large`) yields an unstable centroid with high variance.
  2. **Extreme-value selection bias:** Taking the `max` over **29** independent comparisons heavily inflates the negative score distribution relative to a single positive score ($\mathbb{E}[\max_{k=1..29} S_k] \gg \mathbb{E}[S_{\text{own}}]$).
- **Observed consequence:** `Centroid-assignment AUC = 0.454` (worse than random `0.50`!), recommending `tau_assign = 0.599` with `TPR = 0.233`, `FPR = 0.167`.
- **Follow-up in `Cell 41`:** Re-running on production clusters (26–50 docs) fixed the small-$N$ bug (`AUC = 0.864`, `tau_assign = 0.493`), **but still left a poor operating point** (`TPR = 0.724`, `FPR = 0.131`) — proving that fixing the test alone does not fix the underlying single-centroid limitation.

---

### Bug 5: Retroactive Cluster Label Loss in `Part C` Evaluation (`Cell 47`)
- **Exact mechanism:** During the streaming simulation loop in `Cell 47`:
  ```python
  result = eval_router_c.process_email(row["text"])
  if result["action"] == "buffered":
      bucket = "buffered"  # frozen forever!
  ```
- **Why this fails:** Suppose Emails #1, #2, and #3 all belong to the same novel topic:
  - #1 arrives → logged permanently as `"buffered"`.
  - #2 arrives → logged permanently as `"buffered"`.
  - #3 arrives → triggers `_check_and_promote_buffer()` → logged as `"new_18"`.
  - At scoring time, `adjusted_rand_score` treats #1 and #2 as belonging to a *giant global `"buffered"` cluster* together with every other ungrouped email from every other topic, **even though the router actually promoted them into `new_18`**.
- **Consequence:** Part C ARI (`0.035`) mixes two different errors: (a) true single-linkage chaining and (b) stale `"buffered"` logging that never tracks final cluster membership after promotion.

---

### Bug 6: Silent State / Threshold Drift & Unfiltered Trivial Inputs (`Cells 34, 35, 37`)
- **No empty/low-signal email guard:** In `Cell 37`, an empty string `""` was encoded and inserted directly into `outlier_buffer`, consuming a buffer slot and participating in pairwise similarity matrices.
- **Unnormalized centroid updates:** In `Cell 34._assign_to_cluster`, `self.centroids[topic_id] = (n * old_centroid + embedding) / (n + 1)` never L2-normalizes either the incoming vector or the updated centroid.
- **Sliding-window doc skew:** `initialize_from_bertopic` saves the **first** `max_docs_per_cluster=50` docs (`topic_docs[:50]`), whereas `_assign_to_cluster` keeps the **most recent** 50 (`docs[-50:]`). Over time, `cluster_docs` no longer represents the actual cluster core.
- **Threshold override confusion:** `load_state()` loads centroids/labels from `pickle` but discards the saved thresholds in favor of constructor args, which previously caused stale thresholds to persist across notebook cells.
- **Fragile `pickle` persistence:** Corrupts on partial crashes and breaks whenever class definitions change. *(Already replaced with SQLite WAL mode in Phase 1 `src/store.py`.)*

---

### Bug 7: Static-to-Online Metric Space Mismatch (`Cell 14–16` vs. `Cell 34`)
- **Static layer** clusters in a **5-d non-linear `UMAP` manifold** using Euclidean `HDBSCAN` density.
- **Online layer** discards `UMAP` and `HDBSCAN` completely and assigns new emails via **linear cosine similarity in raw 384-d MiniLM space**.
- **Why this matters:** Clusters that are cleanly separated by local density on the non-linear 5-d UMAP manifold are **not guaranteed to be convex spheres** in raw 384-d cosine space. A linear centroid computed in 384-d can easily overlap with neighboring non-spherical clusters.

---

## 3. Deep Audit of Architectural & ML Bottlenecks

Even after fixing all 7 bugs above, **three core ML bottlenecks** cap production accuracy.

### Bottleneck 1: Single-Centroid Dilution & Snowball Drift
- **Single-centroid dilution:** Real inbox categories are **multi-modal** (one folder often has 2–4 distinct email styles — e.g., automated receipts vs. human billing disputes vs. overdue reminders). In the notebook's own Topic `5` (*Refund Process*), `Cell 40` showed it contained `"Invoice #9922 is attached. Pay it by the 30th."` Averaging distinct sub-types places the single centroid in an empty "no-man's land" between them, lowering similarity to genuine matches.
  - Even in `Cell 40` (*Shipment Tracking*), the test email scored **`0.4645` to the centroid** vs. **`0.5214` to the closest document** — a `+0.057` gap directly demonstrating dilution.
- **Snowball drift:** Because `_assign_to_cluster` immediately folds *every* assigned email (even a barely-passing `0.495` false positive) into the running mean:
  $$\mu_{t+1} = \frac{n\mu_t + e_t}{n+1}$$
  false positives permanently pull the centroid toward unrelated regions of embedding space, causing progressively more misclassifications over time.
- **Evidence in `Cell 53`:** Multiple unrelated novel topics were falsely pulled into existing hubs:
  - Topic `5` (*Refund Process*) falsely absorbed *Billing*, *Customer Feedback*, *Contract Discussions*, *Meetings + Customer Complaints*, *Legal Review + Vendor Negotiation*, and *Procurement*.
  - Topic `0` (*Audit Document Management*) falsely absorbed *Billing*, *Sales Opportunities*, *Customer Success*, *Billing + Project Management*, and *Travel + Expense Reimbursements*.
  - Topic `10` (*Project Updates and Tracking*) falsely absorbed *Product Launches* (all 3 emails) and *Project Updates + Budget Approvals*.

---

### Bottleneck 2: Weak Text Representation & 256-Token Truncation
- **Silent truncation:** `all-MiniLM-L6-v2` has a hard maximum sequence length of **256 word-pieces (~180 words)**. Longer emails silently lose everything after the first ~180 words — often cutting off the actual request buried below greetings, forwarded headers, or context.
- **No email-specific cleaning:** Raw email bodies mix the real message with:
  - Quoted reply chains (`On Mon, ... wrote:`, `> ...`, `-----Original Message-----`),
  - Email signatures, job titles, phone numbers, and social links,
  - Legal/confidentiality footers (which make *completely unrelated* emails from the same company look artificially similar!),
  - HTML boilerplate and whitespace artifacts.
- **Missing structural metadata:** `Subject` lines, `Sender` domains (e.g., `stripe.com`, `github.com`, `delta.com`), and `thread_id` carry enormous discriminative signal and are completely ignored when only raw body text is embedded.
- **Weak older embedding backbone:** Modern local models like `BAAI/bge-base-en-v1.5` (512 tokens), `BAAI/bge-small-en-v1.5` (512 tokens), or `nomic-embed-text-v1.5` (8192 tokens) substantially outperform `all-MiniLM-L6-v2` on semantic retrieval and clustering benchmarks.

---

### Bottleneck 3: Hard Binary Cosine Cutoff Instead of Selective SLM Verification
- **The impossible single threshold:** No single scalar cutoff $\tau$ can simultaneously maximize precision and recall across diverse topics:
  - **Too low (`tau = 0.49`):** High false absorption — in `Cell 53`, **49.4% of novel-topic emails** (`1 - 0.506`) were wrongly shoved into existing topics!
  - **Too high (`tau = 0.65`–`0.70`):** Low recall — legitimate emails with slight phrasing variation fall into the ungrouped buffer.
- **Observed overlap vs. novel score collision (`Cell 45` & `Cell 53`):**
  - Genuine matches scored **`0.54`–`0.67`** (e.g., *Project Updates* `0.601`, `0.624`; *Marketing* `0.620`; *Meetings* `0.545`, `0.671`).
  - False-positive novel emails scored **`0.50`–`0.80`** (e.g., *Internal Announcements* `0.804` → `holiday reminders`; *Technical Documentation* `0.671` → `API debugging`; *Product Launch + Marketing* `0.660` → `Project Updates`).
  - **Their cosine distributions heavily overlap.** A scalar cosine cutoff *cannot* separate semantic nuance inside `[0.45, 0.72]`.
- **Wasted local SLM capacity:** `Qwen2.5-1.5B-Instruct` is already loaded in memory, yet `process_email` never asks it to disambiguate borderline emails using full natural-language understanding of the top candidate group descriptions.

---

## 4. Summary Diagnostic Table (Observed Prototype Metrics)

| Notebook Cell | Metric | Observed Value | Root Cause |
| :--- | :--- | :---: | :--- |
| `Cell 41` | Production centroid AUC | `0.864` | Better than `Cell 43`, but single centroid still leaves `FPR = 13.1%`, `TPR = 72.4%` at `tau = 0.493` |
| `Cell 43` | Eval pairwise AUC (`tau_cluster`) | `0.832` | Good separation on exact-topic pairs, yet `tau = 0.299` still has `FPR = 21.3%` |
| `Cell 43` | Eval centroid AUC (`tau_assign`) | `0.454` | Bug 4: 2-doc LOO centroid vs. `max(29 other centroids)` |
| `Cell 45` | Mean routing purity (3-email clusters) | `0.678` | Single centroid + overlapping cosine range |
| `Cell 47` | Novelty formation Mean ARI | **`0.035`** | Bug 2 (single-linkage chaining at `0.30`) + Bug 5 (stale `"buffered"` labels) |
| `Cell 47` | Novelty formation Mean NMI | `0.581` | Inflated relative to chance-corrected ARI |
| `Cell 48` | New-cluster SLM label similarity | **`0.345`** | Bug 3: raw `Q:/A:` prompt instead of chat template + JSON |
| `Cell 53` | Overall corrected routing accuracy | `0.478` | Combination of Bug 1 + Bottlenecks 1–3 |
| `Cell 53` | Overlap accuracy | **`0.222`** | Bug 1: stale hardcoded IDs `11`, `5` instead of `10`, `4` |
| `Cell 53` | Novel correctly buffered | **`0.506`** | Bottleneck 3: **49.4% false-absorption rate** at `tau = 0.49` |

---

## 5. Target ML Architecture

```mermaid
flowchart TD
    A["Incoming Email (email_id, thread_id, subject, sender, body)"] --> B["Input Guard & Cleaner (skip empty, strip HTML/quotes/sigs/footers, format Subject/From/Body)"]
    B --> C{"Same thread_id already grouped?"}
    C -->|Yes| C1["Rule Fast-Path: assign to thread's group"]
    C -->|No| D["Upgraded Local Embedder (512+ tokens, L2-normalized float32)"]
    D --> E["Multi-Prototype Search (max cosine vs. k=3-5 sub-centroids per group + margin)"]
    E -->|"sim >= tau_high AND margin >= delta"| F["Zone 1 — Fast-Assign (high precision; safe prototype update)"]
    E -->|"sim < tau_low"| G["Zone 3 — Ungrouped Buffer (with timestamp)"]
    E -->|"Gray Zone: tau_low <= sim < tau_high OR margin < delta"| H["Zone 2 — Local Verifier (Qwen chat/JSON on top-3 candidates + UNGROUPED)"]
    H -->|Confirmed group_id| I["Assign (slm_verified; NO prototype drift)"]
    H -->|UNGROUPED| G
    G --> J{"Buffer check triggered?"}
    J -->|Yes| K["Average-Linkage / HDBSCAN + Geometric Cohesion Gate"]
    K --> L{"SLM Coherence & Naming Gate (JSON)"}
    L -->|coherent = true| M["Promote New Group + Re-sweep Buffer (update final membership)"]
    L -->|coherent = false| N["Keep in Buffer (expire stale items after TTL)"]
```

---

## 6. Phase-by-Phase ML Plan

### Phase 1 — Modular ML Baseline & Trustworthy Replay Benchmark *(Completed)*
- **Branch:** `phase1-refactor` (commit `2323ec5`)
- **What is completed:**
  - Extracted notebook logic into clean Python modules: `src/preprocess.py`, `src/embedder.py`, `src/slm.py`, `src/bootstrap.py`, `src/router.py`, `src/store.py`.
  - Replaced `pickle` with atomic SQLite (`WAL` mode) and added `email_id` idempotency.
  - Replaced raw `Q:/A:` completion with `LlamaCppNamer` using `create_chat_completion(..., temperature=0.0, response_format={"type": "json_object"})`.
  - Built `eval/replay_benchmark.py` with chronological **60% init / 40% stream + held-out novel topics** and **Hungarian content-overlap matching** (`scipy.optimize.linear_sum_assignment`), eliminating Bug 1 permanently.
  - Added `tests/test_phase1.py` (7 unit/integration tests).
- **Immediate baseline step before Phase 2:**
  1. Run `python -m pytest -v` to confirm all 7 tests pass.
  2. Run `eval/replay_benchmark.py` on the real dataset (`train.jsonl` / `eval_dataset.json` placed in gitignored `data/`) with `all-MiniLM-L6-v2` to capture the true apples-to-apples baseline row.

---

### Phase 2 — Text Preprocessing, Embedding Upgrade & SLM Prompting
**Objective:** Isolate how much accuracy improves purely from cleaner input text, longer-context local embeddings, and proper chat-templated SLM prompting.

1. **Upgrade `src/preprocess.py` (fixes Bottleneck 2 + Bug 6):**
   - Reject/flag empty or whitespace-only emails before embedding.
   - Strip HTML tags/entities.
   - Strip quoted reply histories (`On <date> ... wrote:`, lines starting with `>`, `-----Original Message-----`).
   - Strip signatures (`-- `, `Best regards,`, `Sent from my iPhone`) and repeated corporate confidentiality footers.
   - Emit structured text emphasizing high-signal fields:
     ```text
     Subject: {cleaned_subject}
     From: {sender_domain}
     Body: {cleaned_body}
     ```
2. **Benchmark local embedding models (`src/embedder.py`) on the identical replay split:**
   - Baseline: `all-MiniLM-L6-v2` (384-d, 256 tokens)
   - Candidate A: `BAAI/bge-small-en-v1.5` (384-d, 512 tokens) — fastest CPU footprint
   - Candidate B: `BAAI/bge-base-en-v1.5` (768-d, 512 tokens) — stronger semantic quality
   - Candidate C: `nomic-embed-text-v1.5` (768-d, up to 8192 tokens) — best for very long emails
   - Enforce `L2` normalization on all vectors (`float32`), fixing Bug 6.
3. **Validate Qwen chat/JSON naming (`LlamaCppNamer` in `src/slm.py`, fixes Bug 3):**
   - Run on 15–20 real topics from `train.jsonl`.
   - Confirm ≥ 99% valid JSON output: `{"label": "2-4 word title", "description": "1 concise sentence"}`.
   - Record single-call latency and RAM usage; compare qualitative clarity against old `Cell 48` outputs.

**Exit Gate:** Select the winning embedding model and cleaner based on improved `existing_group_f1`, reduced `false_absorption_rate`, and clean human-readable labels.

---

### Phase 3 — Multi-Prototype Representation & 3-Zone Routing Funnel
**Objective:** Fix single-centroid dilution, stop snowball drift, and resolve ambiguous gray-zone emails accurately (fixes Bottlenecks 1 & 3 + Bug 7).

1. **Thread fast-path:**
   - If `thread_id` has already been assigned to a group, assign immediately with `source = "thread"` (no embedding or SLM call needed).
2. **Multi-prototype (sub-centroid) representation per group:**
   - Inside each initial cluster, compute $k \in \{1, 3, 5\}$ representative prototypes via `MiniBatchKMeans` (or medoids) and store them normalized.
   - Score incoming email $e$ against group $g$:
     $$S(e, g) = \max_{p \in \mathcal{P}_g} \cos(e, p)$$
   - Compute confidence margin against the runner-up group:
     $$\text{margin} = S(e, g_{(1)}) - S(e, g_{(2)})$$
   - Run ablation comparing $k = 1$ vs. $k = 3$ vs. $k = 5$ on the replay benchmark.
3. **3-Zone threshold calibration (calibrated on real initial-split validation data, NOT 3-email LOO):**
   - **Zone 1 (`FAST_ASSIGN`):** `top1_sim >= tau_high` **and** `margin >= delta` → assign immediately (target **≥ 97% precision**).
   - **Zone 3 (`BUFFER`):** `top1_sim < tau_low` → send directly to ungrouped buffer (target **high recall**).
   - **Zone 2 (`GRAY_ZONE`):** everything in between (or high similarity with low margin) → pass to local verifier.
   - Tune `(tau_high, tau_low, delta)` so **≤ 20–25%** of incoming emails enter the Gray Zone.
4. **Local Gray-Zone Verifier (`src/slm.py`):**
   - Prompt `Qwen2.5-1.5B-Instruct` via `create_chat_completion` with:
     - The cleaned incoming email (subject, sender domain, truncated body),
     - Top-3 candidate groups (`topic_id`, `label`, `description`, 1–2 exemplar subjects),
     - An explicit `"ungrouped"` choice when none fit cleanly.
   - Strict JSON schema:
     ```json
     {"decision": "assign" | "ungrouped", "topic_id": 4, "reason": "short explanation"}
     ```
   - Fail-safe on timeout/invalid JSON: default to `"ungrouped"`.
   - *Optional ablation:* Benchmark a compact local cross-encoder reranker (e.g., `BAAI/bge-reranker-base`) against Qwen for gray-zone speed vs. accuracy.
5. **Drift-proof prototype updates:**
   - Update running prototypes **only** from `fast_vector` (high-confidence) and `user_manual` assignments.
   - Do **not** shift prototypes on `slm_verified` borderline assignments; refresh prototypes periodically from clean members instead.

**Exit Gate:** `existing_group_f1 ≥ 0.85`, `false_absorption_rate < 5%`, and `gray_zone_rate ≤ 25%` on the real replay benchmark.

---

### Phase 4 — Coherent New-Cluster Discovery, Consolidation & Feedback
**Objective:** Fix the `0.035` ARI failure mode permanently, prevent garbage mega-clusters, and keep clusters clean over time (fixes Bugs 2 & 5).

1. **Fix evaluation tracking for promoted buffer items (Bug 5):**
   - Track each email's **final** cluster assignment at end of stream (updating previously `"buffered"` emails when their cluster is promoted), while also reporting *time-to-promotion*.
2. **Replace single-linkage chaining (`_largest_connected_component`):**
   - Compare two non-chaining algorithms on the ungrouped buffer:
     - **Option A:** `AgglomerativeClustering(metric='cosine', linkage='average', distance_threshold=1 - tau_cluster)`
     - **Option B:** `HDBSCAN(min_cluster_size=4, metric='euclidean')` on L2-normalized embeddings (or reduced vectors)
   - Evaluate stability across **5 random stream seeds**.
   - Promote **all** valid clusters discovered in a sweep (not just the single largest).
3. **Two-stage promotion gate:**
   - **Gate 1 (Geometric cohesion):** Require `len(cluster) >= min_new_cluster_size` (e.g., 4) **and** mean intra-cluster pairwise cosine similarity `>= tau_cohesion`.
   - **Gate 2 (SLM coherence & naming):** Call Qwen with `create_chat_completion` + JSON:
     ```json
     {"coherent": true, "label": "Travel Bookings", "description": "Flight confirmations, boarding passes, and hotel reservations."}
     ```
     Only promote when `coherent == true`.
4. **Post-promotion re-sweep & TTL expiration:**
   - Immediately test remaining buffered emails against newly promoted groups so stragglers join cleanly.
   - Expire isolated one-off emails after `buffer_ttl_days` (e.g., 30–60 days) so old noise never acts as a clustering bridge.
5. **Periodic cluster consolidation & drift correction:**
   - Periodically check pairwise similarity between existing groups; if two groups exceed `tau_merge` (e.g., `0.88`) and Qwen confirms equivalence, merge them and rebuild sub-centroids.
   - Provide `correct_assignment(email_id, new_topic_id)` updating the email's group, reinforcing target prototypes, and recording a negative exemplar against the wrong group.

**Exit Gate:** `new_cluster_purity ≥ 0.85`, `new_cluster_ari ≥ 0.65`, zero chained mega-clusters across 5 random stream orders.

---

## 7. Evaluation Protocol & Target Metrics

### Replay Protocol (`eval/replay_benchmark.py`)
1. Load a real, timestamped, labeled email dataset (no 3-email toy centroids).
2. Hold out **2–5 categories as novel** (100% unseen during initial bootstrap).
3. Split remaining known categories chronologically per category:
   - **First 60%** → initial inbox seed.
   - **Last 40% + 100% of novel categories** → incoming online stream.
4. Match router `topic_id`s to true labels using **Hungarian matching** (`scipy.optimize.linear_sum_assignment`).
5. Report metrics both **at arrival time** and **at end of stream** (after buffer promotions).

### Target Metrics
| Metric | Old Notebook | Target | Definition |
| :--- | :---: | :---: | :--- |
| **Existing-Group F1** | `0.222` (overlap acc, Bug 1) | **≥ 0.85** | Macro F1 on known incoming emails |
| **False-Absorption Rate** | **49.4%** (`1 - 0.506`) | **< 5%** | % of novel-topic emails wrongly assigned to existing groups |
| **New-Cluster Purity** | Unmeasured (mixed) | **≥ 0.85** | Fraction of emails in each promoted group belonging to its majority true topic |
| **New-Cluster ARI** | **`0.035`** | **≥ 0.65** | Chance-corrected clustering agreement on novel emails |
| **Label Quality (Sim / Human)** | `0.345` | **≥ 0.65 / clean** | Cosine sim + human review vs. ground-truth label |
| **SLM Valid JSON Rate** | N/A (raw text) | **≥ 99%** | Fraction of SLM outputs parsing cleanly to schema |
| **Gray-Zone Rate** | N/A | **≤ 25%** | % of incoming emails routed to Zone 2 verifier |

---

## 8. Experiment Tracking Matrix

Log every run on the **same real replay split** so each change is proven in isolation:

| Experiment | Embedder | Cleaning | Prototypes ($k$) | Routing | Promotion | Existing F1 | False-Absorb % | Gray-Zone % | New Purity | New ARI | `p95` ms |
| :--- | :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 1 (synthetic smoke) | Hashing | Minimal | 1 | 1-cutoff | Single-link | `0.964` | `0.0%` | `0%` | `0.00` | `0.00` | `3.16` |
| Phase 1 (real baseline) | MiniLM-L6 | Minimal | 1 | 1-cutoff | Single-link | *TBD* | *TBD* | `0%` | *TBD* | *TBD* | *TBD* |
| Phase 2 (clean + embedder) | *BGE / nomic* | Full | 1 | 1-cutoff | Single-link | *TBD* | *TBD* | `0%` | *TBD* | *TBD* | *TBD* |
| Phase 3 (multi-proto + 3-zone) | *Winner* | Full | 3–5 | 3-zone + Qwen | Single-link | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| Phase 4 (cohesion + gate) | *Winner* | Full | 3–5 | 3-zone + Qwen | Avg-link/HDBSCAN + Gate | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## 9. ML Risks, Failure Modes & Mitigations

| Risk / Failure Mode | Root Cause | Mitigation |
| :--- | :--- | :--- |
| **Too many emails trigger Qwen** | `tau_high` too strict or `tau_low` too loose | Tune `(tau_high, tau_low, delta)` jointly on validation split; test compact cross-encoder reranker if Qwen is slow. |
| **Small 1.5B SLM outputs invalid JSON** | Limited instruction capacity | `create_chat_completion`, `temperature=0.0`, `response_format={"type": "json_object"}` (or GBNF grammar), safe fallback to `"ungrouped"` / keyword namer. |
| **Corporate disclaimer similarity spikes** | Shared footer text across unrelated emails | Aggressive footer/disclaimer stripping in `src/preprocess.py` before embedding. |
| **Near-duplicate topics proliferate** | Slight phrasing shift splits one topic into two | Periodic merge check (`centroid_sim > 0.88` + SLM merge confirmation) and post-promotion buffer re-sweep. |
| **Multi-topic emails** | Single email covers two categories (e.g., billing + meeting) | Preserve top-2 candidate scores & confidence margins; avoid shifting prototypes when `margin` is small. |
| **Overfitting thresholds to synthetic eval** | Clean synthetic emails have artificially high separability | Finalize all thresholds strictly on real timestamped email data with inspected error cases. |
