# AI Text X-Ray

AI 文本检测 + 人性化改写 + 写作教练三合一平台。四路投票检测（DeBERTa + qwen3:4b PPL + LR + 统计特征）+ 50M 真人语料库 FAISS 改写 + DeepSeek V3 写作辅导。

> ⚠️ **2026-04-17 审计提示（v6 阶段变更未文档化）**
>
> 以下行号的描述反映 v4 时代状态，和 v6 实际实现不同步。产品方向（DeepSeek-only v6 vs 多模型 v4）需主人决策后再更新：
> - Line 10 "69,176 samples balanced 4-class" → v6 实际 711,520 binary，见 `build_dataset_v6.py`
> - Line 22 API "DeBERTa 4-class" → v6 是 binary classifier
> - Line 72 `generate_dataset.py # 23 models × 6 styles × 20 topics` → v6 用 `build_dataset_v6.py` + DeepSeek API only（600K human + 400K DeepSeek AI）
> - Line 199 "97.6% on 69K balanced" → 这是 v5 on v4 的历史结果，非当前
>
> 参见 `docs/research/2026-04-17-research-loop-0000-ai-detector-restart.md` 和 chronicle 2026-04-17 Turns 3-5。

## Tech Stack

- **Frontend:** Next.js 16 + React 19 + TypeScript + Tailwind CSS 4 + Recharts 3 + Tiptap 3
- **Backend:** Python (DeBERTa + llama.cpp + FAISS + spaCy + SentenceTransformer)
- **AI API:** DeepSeek V3 (OpenAI-compatible, writing assist)
- **Data:** 50M sentence corpus (FAISS IVF+PQ, 2.8GB index) + 69,176 training samples (dataset_v4.jsonl, balanced 4-class)

## Architecture

```
[Browser]
  |
[Next.js 16, port 3000]
  ├── /              Landing page (X-Ray scan animation + CTA → /app)
  ├── /app           AppShell (VSCode-style 3-panel: Detect | Humanize | WritingCenter)
  ├── /blog          Markdown blog (content/posts/*.md)
  │
  ├── /api/analyze        POST → Python port 5001 (llama3.2:1b perplexity + DeBERTa 4-class)
  ├── /api/humanize       POST → Python port 5002 (FAISS + spaCy, 7 rewrite methods)
  └── /api/writing-assist POST → DeepSeek API (7 actions: guide/analyze/expand/tip/lab/report)
```

### Component Tree

```
AppShell.tsx (430 lines, state: activePanel / text / result / activeTab)
  ├── Detect panel: 7 visualization tabs
  │   ├── FeatureOverview    (bar chart: 5 feature scores + AI similarity label)
  │   ├── SentenceAnalysis   (interactive cards: per-sentence scores)
  │   ├── GLTROverlay        (stacked bar: token rank distribution)
  │   ├── PerplexityCurve    (line + scatter: token-level perplexity)
  │   ├── EntropyChart       (histogram: entropy distribution)
  │   ├── BurstinessChart    (histogram: sentence length distribution)
  │   └── SlidingWindowChart (area chart: 10-token sliding window)
  ├── Humanize panel: HumanizeDashboard (lazy, per-sentence 7-method comparison)
  └── WritingCenter (lazy, 3-stage state machine: welcome → conversation → writing)
       ├── Editor.tsx        (Tiptap + trait-color inline annotations)
       ├── ChatPanel.tsx     (Socratic dialogue)
       ├── LabPanel.tsx      (cold→warm rewrite lab, temperature 0/0.7/1.5)
       ├── DailyTipCard.tsx  (35 static tips + AI fallback)
       ├── StepCard.tsx      (step-by-step article structure)
       └── storage.ts        (localStorage persistence)
```

## Directory Structure

```
ai-text-detector/
├── src/
│   ├── app/
│   │   ├── page.tsx, layout.tsx          # Landing + root layout (Geist font, JSON-LD SEO)
│   │   ├── app/page.tsx                  # Main app entry → <AppShell />
│   │   ├── blog/                         # Blog list + [slug] dynamic route
│   │   └── api/{analyze,humanize,writing-assist}/route.ts
│   ├── components/                       # All UI components (see tree above)
│   └── lib/
│       ├── analysis.ts                   # Types (TokenData, AnalysisResult, etc.) + compute functions
│       ├── posts.ts                      # Blog Markdown loader
│       ├── prompts.ts                    # DEAD FILE — replaced by prompts/writing/
│       ├── prompts/writing/              # 7 system prompts (analyze, guide-step, guide-dialogue, expand, daily-tip, lab-rewrite, report[stub])
│       └── writing/                      # types.ts, storage.ts, daily-tips.ts, lab-examples.ts
├── scripts/
│   ├── perplexity.py                     # Detection server (port 5001): PPL (MLX/llama-cpp) + DeBERTa (v6 binary / v4-v5 4-class) + LR v3 + XGBoost fusion + GET /health
│   ├── humanizer.py                      # Humanize server (port 5002): FAISS + spaCy + 7 corpus-grounded methods + GET /health
│   ├── gateway.py                        # Threading HTTP gateway routing /detect → :5001, /humanize → :5002, /health
│   ├── prepare_v6_cleaned.py             # Deduplicate, supplement (PERSUADE 2.0 + ESL + COLING multi-model AI), leak-free train/val/holdout builder
│   ├── train_runpod_v6.py                # DeBERTa-v3-large binary + 8-domain DANN trainer (weighted CE [1.5,1.0], MAX_LEN=768, patience=3, exact HF export parity)
│   ├── eval_holdout_v6.py                # Standalone holdout + red-team + FPR suite evaluator (supports both 2-class v6 and 4-class v4/v5)
│   ├── train_xgboost_fusion.py           # Leak-free OOD XGBoost meta-learner trainer (C2/H4 hardened)
│   ├── build_dataset_v6.py               # Deduplicated HF human dataset collector + DeepSeek clean/adversarial generator
│   ├── calibrate_detector.py             # Calibrate PPL thresholds using dataset_v4.jsonl
│   ├── generate_dataset.py               # Legacy v4 multi-model dataset generator
│   └── build_corpus_colab.py             # Colab: build 50M sentence FAISS index
├── models/
│   ├── detector_v6/ (preferred) → v5/v4  # DeBERTa weights (excluded from git; auto-resolved v6 > v5 > v4 > detector)
│   ├── xgboost_fusion.pkl                # Fusion meta-learner (6 continuous features)
│   └── perplexity_lr_v3.pkl              # LR model (24 features, 86.1% CV)
├── tests/
│   ├── test_unit.py                      # Offline unit tests (stat_score, preprocessing, binary/4-class classify_text, dataset hygiene, DANN mapping)
│   ├── test_detector.py                  # 27 core detection tests (env-configurable DETECTOR_URL)
│   ├── test_redteam.py                   # 35 red team adversarial tests (env-configurable DETECTOR_URL)
│   ├── test_fpr.py                       # 49-sample diverse human FPR suite (env-configurable DETECTOR_URL)
│   └── test_e2e.py                       # 12 full-stack E2E tests (env-configurable FRONTEND_URL / DETECTOR_BASE_URL / HUMANIZER_URL)
├── corpus/                               # FAISS index (2.8GB) + sentences.jsonl (6.7GB)
├── docs/research/                        # 7 research reports (detection, deployment, data, costs)
├── Dockerfile.backend                    # Docker for detection + humanizer
├── fly.toml                              # Fly.io deployment config
├── content/posts/                        # 7 Markdown blog posts
└── .env.local                            # API keys (see Environment section)
```

## Key Conventions

- **Design system:** Warm ivory (#f9f5ef) background, burnt orange (#c96442) accent, subtle tan borders (#e8e2d9). VSCode-style activity bar (dark sidebar) + light content area.
- **Font:** Geist Sans 300 for headings, system sans-serif for body, Geist Mono for code. No Instrument Serif (banned).
- **No emoji in UI.**
- **DeBERTa ai_score formula:** `(P(ai) + P(ai_polished)) × 100` — used as primary score when classifier is available.
- **Heuristic fallback:** When DeBERTa unavailable, weighted 5-feature score used (requires 300+ words minimum).
- **Text limit:** 10,000 chars max (both analyze and humanize endpoints).
- **Lazy loading:** HumanizeDashboard and WritingCenter are `dynamic()` imports.
- **Writing Center 6+1 Traits:** Ideas, Organization, Voice, Word Choice, Sentence Fluency, Conventions, Presentation — each has a trait color for inline annotations.

## 审查机制（每次重大改动前必须执行）

接手项目或做重大改动前，必须按以下 4 层审查，**不允许跳层直接写代码**。

### 第 1 层：数据审查
- 训练数据覆盖了哪些域？**缺了哪些真实使用场景**？（ESL、社交媒体、学生作文、代码注释、翻译文本）
- AI 数据用了几个模型生成？**单模型 = 单模型探测器**，不是通用检测器
- 有没有标注错误？（如 synthetic_clinical_notes 被标为 human）
- 数据源之间有没有重复？（同一 HF 数据集用了多次但标了不同 domain）

### 第 2 层：设计审查
- 模型的假设是什么？这些假设在生产中成立吗？
- 如果有对抗训练（如 DANN），域标签的定义合理吗？（应该按**造成偏差的轴**分域，不是按主题分）
- 分类方式的选择（binary vs multi-class）丢失了什么信息？
- 融合层的特征是否冗余？样本量是否够？

### 第 3 层：验证审查
- 测试集从哪来？**手写 ≠ 真实分布**
- 有没有**完全独立的 holdout 集**？（从未参与任何训练、调参、阈值选择）
- "全绿"是真的好还是过拟合的信号？
- 有没有针对**已知失败案例**的回归测试？

### 第 4 层：投产审查
- 训练环境和推理环境的配置一致吗？（温度、tokenizer 版本、模型精度）
- 短文本/长文本/特殊格式文本的行为是否已知？
- 降级路径是什么？（DeBERTa 不可用时、PPL 模型不可用时）

**输出**：每层至少 1 条发现，按 CRITICAL/HIGH/MEDIUM/LOW 分级。CRITICAL = 会导致生产环境系统性失败。找不到问题说明没认真审查。

## Known Pitfalls

1. **DeBERTa fp16 explodes** — Must call `model.float()` for fp32. M-series Mac + Colab both fail with fp16 DeBERTa-v3.
2. **tokenizer_config.json compat** — Colab transformers 5.x saves `extra_special_tokens` as list; local 4.x needs `additional_special_tokens: []`.
3. **Human training data quality** — Old human samples were incoherent (random sentence concat). Code fixed in generate_dataset.py but 70K dataset NOT regenerated yet.
4. **FAISS Python version** — Use Python 3.11. FAISS has issues with 3.12+.
5. **llama-cpp-python on Apple Silicon** — Metal acceleration compilation can be flaky.
6. **report action is 501 stub** — `/api/writing-assist` report action returns 501, not implemented.
7. ~~**lib/prompts.ts is dead code**~~ — RESOLVED: deleted in be706a4.
8. ~~**WritingCenter always shows welcome**~~ — RESOLVED: current code starts at "workbench" phase directly, no welcome screen.
9. **FAISS index + jsonl = 9GB+ total** — Not suitable for serverless, needs persistent disk.
10. **Tiptap v3 API instability** — Plugin API still evolving, custom extensions may need updates.
11. ~~**llama-cpp-python doesn't support qwen3.5**~~ — RESOLVED: dynamic Ollama model resolution falls back to llama3.2:1b automatically.
12. **tokenizer.vocab_size != model vocab** — Qwen3.5 tokenizer reports 248044 but model has 248320. Use `model(mx.array([[1]])).shape[-1]`.
13. **CoPA contrastive decoding doesn't fool DeBERTa** — 0/6 pass rate. Only changes surface stats, deep classifier catches it. StealthRL (GRPO LoRA) is the correct approach.
14. **PPL human ranges are model-specific** — Don't copy from literature. Calibrate on dataset.jsonl with the same model used for detection.
15. **DeBERTa cross-domain AUROC is 0.5-0.6** — Essentially random on unseen domains. Learns model fingerprints, not universal AI patterns. See docs/research/2026-03-25-14.md.
16. **LR model must match PPL model** — Switching PPL model (e.g. llama3.2:1b → qwen3:4b) requires retraining LR via `scripts/train_lr_local.py`.
17. ~~**Fusion logic is 140+ lines of if-else**~~ — RESOLVED: refactored to simple weighted average with XGBoost meta-learner path. Old if-else removed.
18. **Ollama blob hashes are fragile** — Never hardcode Ollama model paths. Use `_resolve_ollama_blob()` which calls `ollama show --modelfile` to dynamically resolve. Hash changes when Ollama updates.
19. **PPL model must be loaded for reliable detection** — Without PPL, fusion degrades to DeBERTa-only which has 0.5-0.6 AUROC on unseen domains. Server should check PPL availability on startup and warn.
20. **dataset_merged_noised.jsonl is corrupted** — 10% of words replaced with random junk strings. Do not use for training. Only dataset_v4.jsonl is clean and balanced.
21. **Log-rank signal weak with llama3.2:1b** — Mean log-rank shows no separation (AI ~1.04, human ~1.05). Needs ≥8B model for useful signal. Kept in API as informational only.

## Environment Setup

```bash
npm run dev        # Next.js frontend (port 3000)
npm run server     # Python detection service (port 5001, loads llama3.2:1b + DeBERTa)
npm run humanizer  # Python humanize service (port 5002, loads FAISS + spaCy)
```

**Requirements:**
- Node.js + npm
- Python 3.11 (FAISS compat) + pip: `llama-cpp-python==0.3.16`, `transformers`, `torch`, `faiss`, `spacy`, `sentence-transformers`
- Ollama with `llama3.2:1b` model pulled
- DeBERTa weights: auto-resolved (v5 > v4 > symlink), override with `CLASSIFIER_PATH`

**Environment variables** (in `.env.local`):
- `DEEPSEEK_API_KEY` — Writing Center AI (required for /api/writing-assist)
- `PERPLEXITY_SERVER_URL` — Python detection (default: 127.0.0.1:5001)
- `HUMANIZER_SERVER_URL` — Python humanize (default: 127.0.0.1:5002)
- `CLASSIFIER_PATH` — DeBERTa model dir path
- `MODEL_PATH` — llama3.2:1b model path
- `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `QWEN_API_KEY`, `GLM_API_KEY` — dataset generation only

## Detector Scoring

### Four-Signal Fusion + XGBoost Meta-Learner (2026-04-03 overhaul)

Detection uses 4 independent signals combined via **XGBoost meta-learner** (falls back to weighted average if model unavailable):

| Signal | Source | What it measures | Reliability |
|--------|--------|-----------------|-------------|
| DeBERTa | `models/detector/` (v5 preferred, v4 fallback, 738MB) | Token-level style fingerprint | v4: **Unreliable** cross-domain (AUROC 0.5-0.6); v5: adversarial-trained, pending eval |
| PPL | llama3.2:1b via llama-cpp (dynamic Ollama resolution) | Token perplexity (how predictable text is) | Moderate — AI ppl ~5, human ~10-25 |
| LR | `models/perplexity_lr_v3.pkl` | 24-feature logistic regression (PPL + DivEye + SpecDetect + linguistic) | 86.1% CV |
| Stat | Inline in perplexity.py | Sentence length CV, transition word density, punctuation diversity, contractions, hapax ratio, Yule's K | Typo-resistant but coarse |

**Fusion logic** (two paths):
1. **XGBoost** (`models/xgboost_fusion.pkl`, 94.6% OOD accuracy): GradientBoosting trained on 112 out-of-domain samples. Feature weights: DeBERTa 73%, top10 14%, LR 4%, PPL 4%, stat 2%. Uses `predict_proba` → 0-100 score.
2. **Fallback weighted average** (when XGBoost unavailable): LR 30% + DeBERTa 25% + PPL 25% + Stat 20%.

**PPL model resolution** (2026-04-03 fix): Uses `_resolve_ollama_blob()` to dynamically find model path via `ollama show --modelfile`. Falls through `OLLAMA_MODELS = ["qwen3.5:4b", "llama3.2:1b"]` until one loads. Never hardcode blob hashes.

**DeBERTa 4-class** (v5 adversarial-trained preferred, v4 fallback; both RunPod 4090):

| Class | Label | Test Accuracy |
|-------|-------|---------------|
| 0-3 | 4-class overall | **97.6%** (69K balanced dataset, but poor real-world generalization) |

Binary mode: P(human) = P(class 0) + P(class 3), P(ai) = P(class 1) + P(class 2).

**Test coverage** (2026-04-03, 122/124 pass):
- 0/12 false positives on diverse human text (casual, academic, non-native, diary, code, etc.)
- Typos, homoglyphs, casual tone, first-person injection — all detected or flagged uncertain
- Quillbot paraphrase — still bypasses (xfail)
- Binoculars — intentionally disabled (xfail)

### Legacy 5-Feature Heuristic (frontend only, 300+ words)

| Feature | Weight | AI Range | Human Range |
|---------|--------|----------|-------------|
| Perplexity | 30% | 3-8 | 20-50 |
| GLTR Token Rank | 25% | >90% top-10 | <75% |
| Entropy | 25% | 1.0-2.0 | 2.5-3.5 |
| Burstiness | 15% | 0.10-0.20 | 0.35-0.65 |
| Vocabulary TTR | 5% | 0.65-0.80 | 0.75-0.90 |

## Humanizer Methods

| Method | Strategy |
|--------|----------|
| corpus | Semantic nearest human sentence from FAISS |
| structure | Find structurally similar corpus sentence (prefers semantic+structure match over pure structure) |
| transplant | Graft AI entities into human sentence template |
| inject | Insert AI clause objects into human sentence base |
| harvest | Extract best clauses from multiple human matches and combine |
| remix | Rebuild using only corpus vocabulary (fully de-AI) |
| anchor | Human sentence as anchor + append AI facts |

Deprecated methods in `scripts/_deprecated_methods.py`: phrase, collocation, noise, splice.

### CoPA (contrastive decoding) — FAILED
Scripts: `copa_mlx.py`, `copa_proof.py`, `copa_sweep.py`, `copa_utils.py`
Verified FAILED against DeBERTa 98.5% (0/6) and GPTZero (92-98% AI).
Only fools perplexity heuristics, not deep classifiers. May still be useful as part of a pipeline.

### StealthRL (GRPO LoRA) — IN PROGRESS
Script: `train_stealth_colab.ipynb`
Approach: RL fine-tune Qwen2.5-3B with DeBERTa as reward detector.
Reward: `1.0 * (1 - P_ai) + 0.3 * cosine_sim(original, paraphrase)`
Training: Colab T4, ~2-3 hours, LoRA adapter ~50MB → `models/stealth_lora/`
Paper: [StealthRL (arXiv 2602.08934)](https://arxiv.org/abs/2602.08934), reported 97-99% evasion rate
