# antoboxx-autogrouping

Local-model email autogrouping for Antboxx AI.

## Project Structure (Phase 1)

```text
src/
  preprocess.py   # Email formatting and whitespace normalization
  embedder.py     # L2-normalized SentenceTransformer + fast HashingEmbedder fallback
  slm.py          # Chat-templated JSON topic naming via llama.cpp (+ keyword fallback)
  store.py        # SQLite WAL state store replacing fragile pickle files
  bootstrap.py    # Static BERTopic clustering and initial topic builder
  router.py       # Extracted IncrementalTopicRouter with idempotency & safe cloning
eval/
  replay_benchmark.py  # Chronological seed/stream benchmark with Hungarian topic matching
tests/
  test_phase1.py       # Unit & integration tests
```

The original exploration notebook is kept at `Copy_of_Autogrouping_with_slm_layer_iteration_2_using_qwen_k_m.ipynb`.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run unit & integration tests
pytest -v

# Run chronological replay smoke benchmark (synthetic dataset)
python -m eval.replay_benchmark

# Run against your own labeled JSONL dataset
python -m eval.replay_benchmark --data data/emails.jsonl --novel-labels "Travel,Legal"
```

To use real local models (`all-MiniLM-L6-v2` / `BAAI/bge-base-en-v1.5` and Qwen2.5 GGUF), uncomment the optional ML dependencies in `requirements.txt` and pass `--embedder sentence-transformers`.
