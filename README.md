# FinBERT Thesis · Financial Sentiment Analyzer

A Streamlit application for multi-task financial sentiment classification
with self-reflective uncertainty detection and recursive audit memory.

## Features

- **FinBERT Sentiment** — ProsusAI/finbert with softmax probability extraction
- **Temporal Classification** — Heuristic keyword model (Forward-Looking vs Historical)
- **Uncertainty Detection** — Flags rows where max prob < 0.80 (configurable)
- **Audit Memory** — SQLite-backed correction loop; audited sentences show human labels on re-run
- **Financial Terminal UI** — Dark theme with IBM Plex Mono, color-coded badges, prob bars

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                  Streamlit Frontend                  │
│  ┌──────────────┐  ┌───────────┐  ┌──────────────┐ │
│  │  Sample btn  │  │  Results  │  │  Audit Form  │ │
│  └──────┬───────┘  │  Table    │  └──────┬───────┘ │
│         │          └───────────┘         │         │
└─────────┼─────────────────────────────────┼─────────┘
          ▼                                 ▼
┌─────────────────┐               ┌─────────────────┐
│  Inference      │               │  SQLite DB      │
│  Pipeline       │◀── check ────▶│  audit_memory   │
│                 │               │  .db            │
│  ┌───────────┐  │               └─────────────────┘
│  │  FinBERT  │  │  ← Sentiment + softmax probs
│  └───────────┘  │
│  ┌───────────┐  │
│  │ Heuristic │  │  ← Forward-Looking / Historical
│  │ Temporal  │  │
│  └───────────┘  │
└─────────────────┘
```

## Uncertainty Logic

```python
uncertain = max_softmax_probability < UNCERTAINTY_THRESHOLD  # default 0.80
```

Uncertain rows are highlighted in red in the results table.
Audited rows (with human corrections) are highlighted in green.

## Recursive Memory Loop

1. User runs inference on a sample
2. Uncertain or wrong predictions are corrected via the Audit panel
3. Correction saved to `audit_memory.db`
4. On next run, the pipeline checks DB before displaying — audited sentences
   show the **human label** instead of the AI label

## Dataset

Financial PhraseBank (`sentences_75agree` subset) — sentences annotated by
financial experts where ≥75% agreed on the sentiment label.
