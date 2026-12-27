# AI Text X-Ray

Explainable AI text detection, corpus-grounded humanization, and a 6+1 Traits Socratic Writing Center in one Next.js + Python workspace.

## Architecture

```text
Browser
  │
Next.js 16 + React 19 + TypeScript + Tailwind CSS 4 (:3000)
  ├── /                       Landing page with word-level X-Ray scanner preview
  ├── /app                    3-panel workbench (AI Detector | Humanizer | Writing Center)
  ├── /blog                   Markdown engineering log (content/posts/*.md)
  │
  ├── POST /api/analyze       → Python detection backend (:5001, scripts/perplexity.py)
  ├── POST /api/humanize      → Python FAISS humanizer (:5002, scripts/humanizer.py)
  │                             or iterative adversarial mode (DeepSeek V3)
  └── POST /api/writing-assist → DeepSeek V3 writing coach (21 modular blocks, 6+1 Traits)
```

### Detection Pipeline (`scripts/perplexity.py`)

Four independent signals fused via an out-of-domain meta-learner (`models/xgboost_fusion.pkl`, with weighted-average fallback):

1. **DeBERTa-v3 Classifier (`models/detector_v6/` preferred, falls back to `v5`/`v4`/`detector`)**:
   - Supports **v6 binary** (`human` vs `ai`, `MAX_LEN=768`, weighted CE `[1.5, 1.0]`, 8-domain DANN) and legacy **v4/v5 4-class** checkpoints (`MAX_LEN=512`).
   - Post-hoc temperature scaling (`DEBERTA_TEMPERATURE=2.0`) + logit-gap uncertainty gating (`logit_gap < 2.0` → `uncertain`).
2. **Perplexity & Token Rank (GLTR)**:
   - Apple Silicon MLX (`mlx-community/Qwen3.5-4B-4bit`) or `llama-cpp-python` via dynamic Ollama blob resolution (`qwen3.5:4b` → `llama3.2:1b`).
   - Computes token-level perplexity, sliding-window minimum perplexity, entropy, DivEye surprisal diversity (10 features), and SpecDetect spectral energy.
3. **24-Feature Logistic Regression (`models/perplexity_lr_v3.pkl`)**:
   - Combines 16 token-level features with 8 spaCy linguistic features.
4. **Typo-Resistant Stylometrics (`compute_stat_score`)**:
   - Sentence length burstiness CV, hapax ratio, Yule's K, function-word distribution, discourse-marker density, contraction rate, punctuation diversity, and sentence-starter diversity.
5. **Adversarial Preprocessing & Segment Analysis**:
   - Normalizes Greek/Cyrillic homoglyphs, strips emoji/dialogue wrappers/Markdown, merges split short sentences, and runs 3-sentence sliding-window variance analysis for sandwich/hybrid text detection.

### Corpus-Grounded Humanizer (`scripts/humanizer.py`)

Matches AI sentences against a 50M-sentence pre-2019 human corpus (FAISS IVF+PQ index + disk-backed byte-offset `SentenceStore`) with 7 active rewrite strategies: `corpus`, `structure`, `transplant`, `inject`, `harvest`, `remix`, and `anchor`.

### Writing Center (`src/components/writing/`)

Modular 21-block composition workbench (Pre-Writing → Planning → Drafting → Reviewing → Revising → Editing → Proofreading → Publishing → Reflecting) with server-side validated block prompts, Tiptap inline trait annotations, and an interactive Temperature Lab.

## Quick Start

### 1. Frontend (Next.js)

```bash
npm ci
npm run dev          # http://localhost:3000
```

### 2. Detection Backend

```bash
pip install -r requirements.txt
ollama pull llama3.2:1b
python3 scripts/perplexity.py    # http://127.0.0.1:5001 (GET /health, POST /analyze)
```

Optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `PERPLEXITY_SERVER_URL` | `http://127.0.0.1:5001` | Detection backend URL for Next.js `/api/analyze` |
| `HUMANIZER_SERVER_URL` | `http://127.0.0.1:5002` | Humanizer backend URL for Next.js `/api/humanize` |
| `CLASSIFIER_PATH` | auto (`detector_v6` → `v5` → `v4` → `detector`) | Path to DeBERTa checkpoint directory |
| `DEBERTA_TEMPERATURE` | `2.0` | Post-hoc softmax temperature |
| `DEBERTA_MAX_LEN` | `768` | Max token length for binary v6 classifier |
| `DEBERTA_THRESHOLD` | `0.5` | Classification probability threshold |
| `MODEL_PATH` | auto via Ollama | Optional custom GGUF model path for `llama-cpp` |
| `DEEPSEEK_API_KEY` | — | Required for `/api/writing-assist` and adversarial humanizer mode |

### 3. Humanizer Backend (Optional, Requires FAISS Corpus)

```bash
python3 -m spacy download en_core_web_sm
python3 scripts/humanizer.py --port 5002 --corpus-dir corpus
```

## Training & Evaluation Pipeline (DeBERTa v6)

```bash
# 1. Clean, deduplicate, supplement (PERSUADE 2.0 + ESL + COLING multi-model AI),
#    and produce leak-free train / val / holdout splits
python3 scripts/prepare_v6_cleaned.py \
  --raw-v6 dataset_v6.jsonl \
  --out-dir data_v6_work

# 2. Train DeBERTa-v3-large binary + 8-domain DANN (bf16, MAX_LEN=768, weight=[1.5,1.0])
python3 scripts/train_runpod_v6.py \
  --train-file data_v6_work/train_v6.jsonl \
  --val-file data_v6_work/val_v6.jsonl \
  --output-dir models/detector_v6 \
  --epochs 5 --patience 3 --max-len 768 \
  --class-weights 1.5,1.0 --dann-lambda-max 0.5

# 3. Evaluate apples-to-apples on leak-free holdout + red-team + FPR suites
python3 scripts/eval_holdout_v6.py \
  --model-dir models/detector_v6 \
  --holdout data_v6_work/holdout_v6.jsonl \
  --val-file data_v6_work/val_v6.jsonl \
  --output-json eval_v6.json
```

## Verification & Testing

```bash
# Frontend static checks & production build
npx tsc --noEmit
npm run lint
npm run build

# Offline Python unit tests (no server or GPU weights needed)
pytest tests/test_unit.py -v

# Live integration / red-team / FPR / E2E tests (requires running backend/frontend)
pytest tests/test_detector.py tests/test_redteam.py tests/test_fpr.py -v
pytest tests/test_e2e.py -v
```

## Latest DeBERTa v6 Benchmark (Retrained 2026-12-27)

Trained on Win1 RTX 5080 (`microsoft/deberta-v3-large`, binary + 8-domain DANN `lambda_max=0.5`, weighted CE `[1.5, 1.0]`, `MAX_LEN=768`, 5 epochs / `patience=3`, 14,400 balanced samples from deduplicated v6 + PERSUADE 2.0 + ELI5/JFLEG ESL + COLING 2025 multi-model AI; best checkpoint Epoch 2 `val AUROC=0.9976`, `export_parity=0.00e+00`).

Apples-to-apples standalone DeBERTa comparison (`T=2.0, thr=0.50`) on a leak-free **1,475-sample holdout** (`800` human: 250 PERSUADE 2.0 student essays + 200 ESL + 350 COLING dev human; `675` AI across 9 models):

| Metric | Baseline v4 (`4-class base`) | Retrained v6 (`binary large+DANN`) | Gate |
|---|---:|---:|---|
| Holdout AUROC | `0.6910` | **`0.9585`** | — |
| Holdout F1 | `0.0000` | **`0.9068`** | — |
| Multi-Model AI TPR (9 models, n=675) | `0.00%` | **`89.33%`** (GPT-4o `100%`, GPT-4 `98.7%`) | `> 85%` PASS |
| Student Essay FPR (PERSUADE 2.0, n=250) | `0.00%` (all-human) | **`0.00%`** (`0/250`) | `< 3%` PASS |
| ESL Human FPR (n=200) | `0.00%` (all-human) | **`0.00%`** (`0/200`) | — |
| Holdout Overall Human FPR (n=800) | `0.00%` (all-human) | **`6.50%`** (`52/800`, all in COLING dev) | `< 5%` (+1.50 pp) |
| Red-Team 15 Human FP (standalone DeBERTa) | `0/15` (all-human) | **`7/15`** (`5/15` w/ `logit_gap>=2.0`) | `<= 1` (needs v6 fusion) |
| Red-Team AI Style / Bypass TPR | `0.00%` / `0.00%` | **`100.0%` / `100.0%`** | — |

Retrained weights and JSON evaluation artifacts are archived on Google Drive (`1.638 GiB`, MD5 verified via `rclone check --one-way`):
`gdrive:Agent-Hub-Assets/03-Project-Large-Assets/ai-text-detector-retrained/`

To use locally, download `detector_v6/` to `models/detector_v6/` (automatically preferred by `scripts/perplexity.py` and `entrypoint.sh`), then retrain the OOD fusion meta-learner (`scripts/train_xgboost_fusion.py`) against the live v6 + PPL server.

## Deployment

Backend container and Fly.io configuration are provided in [Dockerfile.backend](Dockerfile.backend), [entrypoint.sh](entrypoint.sh), [scripts/gateway.py](scripts/gateway.py), and [fly.toml](fly.toml). Large model checkpoints and FAISS corpora are excluded from Git and mounted via persistent storage.
