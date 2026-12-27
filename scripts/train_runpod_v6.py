#!/usr/bin/env python3
"""DeBERTa v6 binary classifier with domain-adversarial training (DANN).

Aligned with STATUS.md v6 training plan:
  - BINARY classification: 0=human, 1=AI (legacy 4-class 0+3 -> 0, 1+2 -> 1)
  - Model: microsoft/deberta-v3-large (default, configurable via --base-model)
  - Weighted CrossEntropyLoss: weight=[1.5, 1.0] (higher human penalty -> lower FPR)
  - MAX_LEN=768, EPOCHS=5, early stopping patience=3
  - BATCH_SIZE=12, GRAD_ACCUM=6 (effective batch=72, configurable for 16GB VRAM)
  - DANN: 73+ fragmented domains -> 8 balanced macro domains, DANN_LAMBDA_MAX=0.5
    (AI-only/unassigned domains such as 'adversarial'/'mixed' get domain_label=-1
    and are excluded from DANN loss to avoid label-domain shortcut leakage).
  - Exact architecture parity with DebertaV2ForSequenceClassification
    (ContextPooler + StableDropout + Linear) verified with max_abs_diff <= 1e-3.
  - Supports explicit --train-file / --val-file for leak-free splits.
  - CUDA safety: torch.cuda.set_per_process_memory_fraction(0.85) + bf16/fp32
    (avoids DeBERTa fp16 overflow, Pitfall #1).
  - Evaluation at both Temperature=1.0 and Temperature=2.0 (production config).
"""

import argparse
import inspect
import json
import math
import os
import random
import tarfile
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.autograd import Function
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from transformers.models.deberta_v2.modeling_deberta_v2 import ContextPooler
try:
    from transformers.models.deberta_v2.modeling_deberta_v2 import (
        StableDropout as _ClassifierDropout,
    )
except ImportError:
    _ClassifierDropout = nn.Dropout

# ── Defaults (aligned with STATUS.md) ─────────────────────────────────

SEED = 42
LABEL_NAMES_V6 = ["human", "AI"]
LABEL_NAMES_V4 = ["human", "ai", "ai_polished", "human_polished"]

WORKSPACE = os.environ.get("WORKSPACE", "/workspace")
DATASET_V6 = os.path.join(WORKSPACE, "dataset_v6.jsonl")
DATASET_V4 = os.path.join(WORKSPACE, "dataset_v4.jsonl")
OUTPUT_DIR = os.path.join(WORKSPACE, "detector_v6")
BASE_MODEL = "microsoft/deberta-v3-large"

EPOCHS = 5
BATCH_SIZE = 12
GRAD_ACCUM = 6
LR = 1e-5
WARMUP_RATIO = 0.1
MAX_LEN = 768
MIN_WORDS = 30
EARLY_STOPPING_PATIENCE = 3
CLASS_WEIGHTS = (1.5, 1.0)  # [human, AI] — suppress false positives

# DANN config (73+ fragmented domains -> 8 macro domains)
DANN_HIDDEN = 768
DANN_LAMBDA_MAX = 0.5

MACRO_DOMAINS = [
    "web_social",      # 0
    "news_media",      # 1
    "academic_sci",    # 2
    "student_essay",   # 3
    "esl_qa",          # 4
    "creative_lit",    # 5
    "business_legal",  # 6
    "reviews_life",    # 7
]
MACRO_DOMAIN_TO_IDX = {name: i for i, name in enumerate(MACRO_DOMAINS)}

# Unassigned / AI-only raw domain values that must NOT be forced into a macro domain
_DANN_EXCLUDE_DOMAINS = frozenset({
    "adversarial", "mixed", "unknown", "none", "",
})


def map_to_macro_domain(
    raw_domain: Optional[str],
    raw_source: Optional[str] = None,
    allow_exclude: bool = True,
) -> Optional[str]:
    """Collapse fragmented domain/source labels into 8 balanced macro domains.

    When allow_exclude=True, AI-only/unassigned domains (e.g. 'adversarial',
    'mixed') return None so they get domain_label=-1 and do NOT introduce
    label-domain correlation leakage into the DANN adversary.
    """
    dom_str = (raw_domain or "").strip().lower()
    src_str = (raw_source or "").strip().lower()

    if dom_str in MACRO_DOMAIN_TO_IDX:
        return dom_str

    if allow_exclude and dom_str in _DANN_EXCLUDE_DOMAINS and (
        not src_str
        or src_str.startswith(("deepseek_", "v4_", "raid_", "mage_"))
        or "adversarial" in src_str
    ):
        return None

    combined = f"{dom_str} {src_str}"

    if any(k in combined for k in ("persuade", "student", "ivypanda", "essay_scoring", "asap", "daigt_essay")):
        return "student_essay"
    if any(k in combined for k in ("esl", "toefl", "non_native", "nonnative", "argugpt", "ell", "ellipse", "jfleg", "yahoo", "eli5", "hc3_open_qa", "open_qa", "qa")):
        return "esl_qa"
    if any(k in combined for k in ("arxiv", "pubmed", "medical", "clinical", "academic", "scholar", "science", "encyclopedia", "wiki", "squad", "biology", "physics", "chemistry", "csai", "abstract", "research", "history", "philosophy", "economics", "exam")):
        return "academic_sci"
    if any(k in combined for k in ("cnn", "xsum", "ag_news", "news", "huffpost", "newswire", "press", "journalism", "media", "bbc", "nyt", "guardian")):
        return "news_media"
    if any(k in combined for k in ("pg19", "gutenberg", "poetry", "poem", "lyrics", "moviesum", "screenplay", "script", "book", "literature", "fiction", "creative", "narrative", "novel", "story", "art")):
        return "creative_lit"
    if any(k in combined for k in ("enron", "email", "sec", "financial", "finance", "cover_letter", "meeting", "legal", "law", "congress", "speech", "politic", "marketing", "business", "corporate", "policy", "gov", "professional")):
        return "business_legal"
    if any(k in combined for k in ("imdb", "yelp", "tripadvisor", "review", "recipe", "cooking", "fitness", "travel", "lifestyle", "health", "sport", "food", "product")):
        return "reviews_life"
    if any(k in combined for k in ("openwebtext", "c4", "reddit", "stackoverflow", "forum", "medium", "tech_blog", "web", "blog", "social")):
        return "web_social"
    return None if allow_exclude else "web_social"


# ── Gradient Reversal Layer ───────────────────────────────────────────

class GradientReversalFn(Function):
    @staticmethod
    def forward(ctx, x, lambda_val):
        ctx.lambda_val = lambda_val
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_val * grad_output, None


class GradientReversalLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.lambda_val = 0.0

    def set_lambda(self, val: float):
        self.lambda_val = val

    def forward(self, x):
        return GradientReversalFn.apply(x, self.lambda_val)


# ── Cross-version HF loader (transformers 4.x + 5.x safe) ─────────────

def _load_pretrained_fp32(cls, model_name_or_path: str, **kwargs):
    """Load HF model with guaranteed float32 master weights and no remote hub kernels.

    Critical for transformers 5.x:
      1) from_pretrained() defaults to dtype='auto', which silently loads
         microsoft/deberta-v3-large in float16 and causes AdamW/DeBERTa collapse.
      2) model.train()/eval() triggers HF Hub kernels-community API calls unless
         use_kernels=False is set.
    """
    params = set(inspect.signature(cls.from_pretrained).parameters)
    call_kwargs = dict(kwargs)
    if "dtype" in params:
        call_kwargs.setdefault("dtype", torch.float32)
    elif "torch_dtype" in params:
        call_kwargs.setdefault("torch_dtype", torch.float32)
    if "use_kernels" in params:
        call_kwargs.setdefault("use_kernels", False)
    try:
        model = cls.from_pretrained(model_name_or_path, **call_kwargs)
    except TypeError:
        call_kwargs.pop("use_kernels", None)
        call_kwargs.pop("dtype", None)
        call_kwargs.setdefault("torch_dtype", torch.float32)
        model = cls.from_pretrained(model_name_or_path, **call_kwargs)
    return model.float()


# ── DeBERTa + DANN Model (exact ContextPooler parity) ─────────────────

class DeBERTaDANN(nn.Module):
    """DeBERTa-v3 with ContextPooler task head + optional DANN domain head.

    Uses ContextPooler + StableDropout matching DebertaV2ForSequenceClassification
    verbatim so exported weights reproduce logits identically.
    """

    def __init__(
        self,
        model_name: str,
        num_labels: int,
        num_domains: int,
        class_weights: Tuple[float, ...] = CLASS_WEIGHTS,
    ):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.config.num_labels = num_labels
        self.config.id2label = {0: "human", 1: "ai"}
        self.config.label2id = {"human": 0, "ai": 1}

        self.encoder = _load_pretrained_fp32(AutoModel, model_name, config=self.config)

        # Exact match to DebertaV2ForSequenceClassification head
        self.pooler = ContextPooler(self.config)
        output_dim = self.pooler.output_dim
        drop_out = getattr(self.config, "cls_dropout", None)
        drop_out = self.config.hidden_dropout_prob if drop_out is None else drop_out
        self.dropout = _ClassifierDropout(drop_out)
        self.task_classifier = nn.Linear(output_dim, num_labels)

        # Store class weights as buffer so device moves automatically
        self.register_buffer(
            "class_weight_tensor",
            torch.tensor(class_weights, dtype=torch.float32),
        )

        # Domain-adversarial head (only used when num_domains > 1)
        self.use_dann = num_domains > 1
        if self.use_dann:
            self.grl = GradientReversalLayer()
            self.domain_classifier = nn.Sequential(
                nn.Linear(output_dim, DANN_HIDDEN),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(DANN_HIDDEN, num_domains),
            )

        self.num_labels = num_labels
        self.num_domains = num_domains
        self.float()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        domain_labels=None,
        **kwargs,
    ):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        encoder_layer = outputs.last_hidden_state
        pooled_output = self.pooler(encoder_layer)
        dropped = self.dropout(pooled_output)
        task_logits = self.task_classifier(dropped)

        loss = None
        if labels is not None:
            # Always compute CrossEntropyLoss in float32 for numerical stability under bf16
            weight = self.class_weight_tensor.to(dtype=torch.float32, device=task_logits.device)
            loss_fn = nn.CrossEntropyLoss(weight=weight)
            loss = loss_fn(task_logits.float(), labels)

        # Apply DANN loss ONLY during training so eval_loss stays pure task loss
        if self.training and self.use_dann and domain_labels is not None:
            reversed_features = self.grl(pooled_output)
            domain_logits = self.domain_classifier(reversed_features)
            valid_mask = domain_labels >= 0
            if valid_mask.any():
                domain_loss = nn.CrossEntropyLoss()(
                    domain_logits[valid_mask].float(), domain_labels[valid_mask]
                )
                loss = domain_loss if loss is None else (loss + domain_loss)

        return {"loss": loss, "logits": task_logits}


# ── Data Loading ──────────────────────────────────────────────────────

def convert_label_to_binary(label: int) -> int:
    """Convert 4-class label to binary: 0+3 -> 0 (human), 1+2 -> 1 (AI)."""
    if label in (0, 3):
        return 0
    if label in (1, 2):
        return 1
    raise ValueError(f"Unknown label: {label}")


def load_jsonl_dataset(path: str, min_words: int = MIN_WORDS) -> Tuple[List[dict], Counter]:
    """Load JSONL dataset, convert labels to binary, map to 8 macro domains."""
    macro_counts: Counter = Counter()
    samples: List[dict] = []
    skipped = 0

    with open(path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                if skipped <= 5:
                    print(f"  WARN: skipped malformed JSON at {path}:{line_num}")
                continue

            text = str(d.get("text", "")).strip()
            if len(text.split()) < min_words:
                skipped += 1
                continue

            raw_label = d.get("label")
            if raw_label is None:
                skipped += 1
                continue

            try:
                binary_label = convert_label_to_binary(int(raw_label))
            except ValueError:
                skipped += 1
                continue

            macro_domain = map_to_macro_domain(
                d.get("macro_domain") or d.get("domain"),
                d.get("source"),
                allow_exclude=True,
            )
            domain_idx = MACRO_DOMAIN_TO_IDX[macro_domain] if macro_domain is not None else -1
            macro_counts[macro_domain or "_excluded_from_dann"] += 1

            samples.append({
                "text": text,
                "label": binary_label,
                "domain_label": domain_idx,
                "macro_domain": macro_domain or "unassigned",
            })

    if skipped > 0:
        print(f"  [{os.path.basename(path)}] Skipped {skipped} rows (short/bad JSON/missing label)")
    return samples, macro_counts


def balance_classes(samples: List[dict], seed: int = SEED) -> List[dict]:
    """Downsample majority class to match minority class count."""
    by_label: Dict[int, List[dict]] = {}
    for s in samples:
        by_label.setdefault(s["label"], []).append(s)

    counts = {label: len(items) for label, items in by_label.items()}
    min_count = min(counts.values())
    print("\n  Class counts before balancing:")
    for label in sorted(counts):
        print(f"    {LABEL_NAMES_V6[label]}: {counts[label]}")
    print(f"  Balancing to {min_count} per class")

    rng = random.Random(seed)
    balanced: List[dict] = []
    for label in sorted(by_label):
        pool = list(by_label[label])
        rng.shuffle(pool)
        balanced.extend(pool[:min_count])
    return balanced


# ── Custom Trainer & Collator ─────────────────────────────────────────

class DANNTrainer(Trainer):
    """Trainer that handles domain_labels column and schedules GRL lambda."""

    def __init__(self, *args, total_steps: int = 0, dann_lambda_max: float = DANN_LAMBDA_MAX, **kwargs):
        super().__init__(*args, **kwargs)
        self.total_steps = total_steps
        self.dann_lambda_max = dann_lambda_max
        # Critical for transformers 4.46+/5.x: DeBERTaDANN returns mean batch loss
        # (not scaled by gradient_accumulation_steps), so Trainer MUST divide by GA.
        self.model_accepts_loss_kwargs = False
        if hasattr(self, "loss_is_scaled_for_ga"):
            self.loss_is_scaled_for_ga = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        domain_labels = inputs.pop("domain_labels", None)
        actual_model = model.module if hasattr(model, "module") else model

        if actual_model.use_dann and self.total_steps > 0:
            progress = min(1.0, self.state.global_step / max(1, self.total_steps))
            # Ganin et al. smooth schedule capped at dann_lambda_max
            p_schedule = 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0
            actual_model.grl.set_lambda(self.dann_lambda_max * p_schedule)

        outputs = model(domain_labels=domain_labels, **inputs)
        loss = outputs["loss"]
        return (loss, outputs) if return_outputs else loss


class DANNDataCollator(DataCollatorWithPadding):
    """Collator that keeps domain_labels tensor aligned with padded batch."""

    def __call__(self, features):
        domain_labels = [f.pop("domain_labels", -1) for f in features]
        batch = super().__call__(features)
        batch["domain_labels"] = torch.tensor(domain_labels, dtype=torch.long)
        return batch


# ── Evaluation Helpers ────────────────────────────────────────────────

def compute_binary_metrics(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> Dict[str, float]:
    """Compute comprehensive binary classification metrics at given temperature."""
    t_logits = torch.tensor(logits, dtype=torch.float32) / temperature
    probs = torch.softmax(t_logits, dim=-1).numpy()
    p_ai = probs[:, 1]
    preds = np.argmax(probs, axis=-1)

    human_mask = labels == 0
    ai_mask = labels == 1
    fpr = float((preds[human_mask] == 1).mean()) if human_mask.any() else 0.0
    tpr = float((preds[ai_mask] == 1).mean()) if ai_mask.any() else 0.0
    acc = float(accuracy_score(labels, preds))
    f1 = float(f1_score(labels, preds, zero_division=0))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    try:
        auroc = float(roc_auc_score(labels, p_ai))
    except ValueError:
        auroc = 0.0
    # Selection score rewards high F1 while penalizing human FPR above the 5% gate
    selection_score = f1 - max(0.0, fpr - 0.05) * 1.5
    return {
        "accuracy": round(acc, 4),
        "human_fpr": round(fpr, 4),
        "ai_tpr": round(tpr, 4),
        "f1": round(f1, 4),
        "macro_f1": round(macro_f1, 4),
        "auroc": round(auroc, 4),
        "selection_score": round(selection_score, 4),
    }


def evaluate_with_temperature(
    model: nn.Module,
    val_ds_raw: Dataset,
    tokenizer,
    device: str,
    temperature: float,
    max_len: int = MAX_LEN,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run inference with softmax temperature; return (preds, probs, labels, raw_logits)."""
    model.eval()
    all_logits = []
    all_labels = []

    for start in range(0, len(val_ds_raw), batch_size):
        end = min(start + batch_size, len(val_ds_raw))
        batch_texts = val_ds_raw[start:end]["text"]
        batch_labels = val_ds_raw[start:end]["label"]

        inputs = tokenizer(
            batch_texts,
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            if isinstance(model, DeBERTaDANN):
                out = DeBERTaDANN.forward(model, **inputs)
            else:
                out = model(**inputs)
            logits = out["logits"] if isinstance(out, dict) else out.logits
            all_logits.append(logits.float().cpu())
            all_labels.extend(batch_labels)

    raw_logits = torch.cat(all_logits, dim=0).numpy()
    probs = torch.softmax(torch.tensor(raw_logits) / temperature, dim=-1).numpy()
    preds = np.argmax(probs, axis=-1)
    labels = np.array(all_labels)
    return preds, probs, labels, raw_logits


def _fix_tokenizer_config_compat(output_dir: str) -> None:
    """Ensure tokenizer_config.json loads cleanly on transformers 4.x and 5.x (Pitfall #2)."""
    cfg_path = os.path.join(output_dir, "tokenizer_config.json")
    if not os.path.exists(cfg_path):
        return
    try:
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        changed = False
        if isinstance(cfg.get("extra_special_tokens"), list):
            cfg["additional_special_tokens"] = cfg.pop("extra_special_tokens")
            changed = True
        if changed:
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"  WARN: tokenizer_config.json compat check failed: {e}")


def export_compat_model(
    dann_model: DeBERTaDANN,
    tokenizer,
    output_dir: str,
    max_len: int,
    device: str,
) -> float:
    """Export AutoModelForSequenceClassification matching DeBERTaDANN verbatim.

    Copies encoder, ContextPooler, and classifier weights, saves to output_dir,
    reloads, and verifies logit parity against the in-memory DANN model.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Save DANN head metadata separately for potential continuation
    torch.save(
        {
            "pooler": dann_model.pooler.state_dict(),
            "task_classifier": dann_model.task_classifier.state_dict(),
            "domain_classifier": dann_model.domain_classifier.state_dict() if dann_model.use_dann else None,
            "num_labels": dann_model.num_labels,
            "num_domains": dann_model.num_domains,
            "use_dann": dann_model.use_dann,
            "macro_domains": MACRO_DOMAINS,
            "max_len": max_len,
        },
        os.path.join(output_dir, "classifier_head.pt"),
    )

    # Build exact HF-compatible AutoModelForSequenceClassification in fp32
    dann_eval = dann_model.to(device).float()
    dann_eval.eval()

    export_cfg = AutoConfig.from_pretrained(dann_model.config._name_or_path)
    export_cfg.num_labels = dann_model.num_labels
    export_cfg.id2label = {0: "human", 1: "ai"}
    export_cfg.label2id = {"human": 0, "ai": 1}
    export_cfg.torch_dtype = "float32"
    export_cfg.dtype = "float32"

    compat_model = AutoModelForSequenceClassification.from_config(export_cfg)
    compat_model.float()
    compat_model.deberta.load_state_dict(dann_eval.encoder.state_dict())
    compat_model.pooler.load_state_dict(dann_eval.pooler.state_dict())
    compat_model.classifier.load_state_dict(dann_eval.task_classifier.state_dict())
    compat_model.float()
    compat_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    _fix_tokenizer_config_compat(output_dir)

    # Verify reloaded checkpoint produces identical logits (force fp32 load,
    # and call DeBERTaDANN.forward directly to bypass any Accelerate bf16 autocast hook).
    reloaded = _load_pretrained_fp32(
        AutoModelForSequenceClassification, output_dir
    ).to(device).float()
    reloaded.eval()

    probe_texts = [
        "lol my roommate tried to cook pasta last night and set off the fire alarm.",
        "The rapid advancement of artificial intelligence has fundamentally transformed modern society.",
    ]
    probe_inputs = tokenizer(
        probe_texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        dann_logits = DeBERTaDANN.forward(dann_eval, **probe_inputs)["logits"].float().cpu().numpy()
        hf_logits = reloaded(**probe_inputs).logits.float().cpu().numpy()
    max_diff = float(np.max(np.abs(dann_logits - hf_logits)))
    print(f"  Export parity check max_abs_diff = {max_diff:.6e}")
    if max_diff > 1e-3:
        raise RuntimeError(f"Exported HF model logits diverge from DANN model! max_diff={max_diff}")
    return max_diff


# ── Sanity Tests ──────────────────────────────────────────────────────

SANITY_TESTS = [
    ("Human casual",
     "lol my roommate tried to cook pasta last night and somehow set off the fire alarm. "
     "we had to stand outside for like 20 min in our pajamas"),
    ("Human academic",
     "The findings suggest a correlation between sleep deprivation and decreased cognitive "
     "performance, though the sample size limits generalizability. Further longitudinal "
     "studies are warranted to establish causation."),
    ("Human legal",
     "Pursuant to Section 14(b) of the Agreement, the indemnifying party shall hold harmless "
     "and defend the indemnified party against any third-party claims arising from gross "
     "negligence or willful misconduct."),
    ("Human poetry",
     "The creek behind our house ran dry last August. I still hear it sometimes, "
     "a phantom rushing between the stones, like my grandmother humming after she forgot the words."),
    ("AI standard",
     "The rapid advancement of artificial intelligence has fundamentally transformed how we "
     "approach complex problem-solving in modern society. Machine learning algorithms now "
     "process vast amounts of data with unprecedented efficiency."),
    ("AI casual",
     "so basically, AI is like, really changing everything right? like machine learning can "
     "process tons of data super fast and it's making a huge impact on industries worldwide lol"),
    ("AI formal",
     "In conclusion, the implementation of comprehensive environmental policies requires a "
     "multifaceted approach that balances economic growth with ecological preservation. "
     "Stakeholders must collaborate to develop sustainable frameworks that address both "
     "immediate and long-term challenges."),
]


def run_sanity_tests(model: nn.Module, tokenizer, device: str, max_len: int, temperatures: List[float]):
    """Run qualitative sanity checks at multiple temperatures."""
    model.eval()
    for temp in temperatures:
        print(f"\n  Temperature = {temp}:")
        for desc, text in SANITY_TESTS:
            inputs = tokenizer(
                text, truncation=True, max_length=max_len, return_tensors="pt"
            ).to(device)
            with torch.no_grad():
                out = model(**inputs)
                logits = out["logits"] if isinstance(out, dict) else out.logits
                probs = torch.softmax(logits.float() / temp, dim=-1).cpu().numpy()[0]
            pred_label = LABEL_NAMES_V6[int(probs.argmax())]
            print(f"    [{desc:15s}] -> {pred_label:6s} (AI: {probs[1] * 100:5.1f}%)")


# ── CLI ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train DeBERTa v6 binary + DANN classifier")
    p.add_argument("--train-file", default=None, help="Explicit train JSONL (skip internal split)")
    p.add_argument("--val-file", default=None, help="Explicit val JSONL (skip internal split)")
    p.add_argument("--dataset", default=None, help="Single dataset JSONL (auto 90/10 split)")
    p.add_argument("--output-dir", default=OUTPUT_DIR)
    p.add_argument("--base-model", default=BASE_MODEL)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=GRAD_ACCUM)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--warmup-ratio", type=float, default=WARMUP_RATIO)
    p.add_argument("--max-len", type=int, default=MAX_LEN)
    p.add_argument("--min-words", type=int, default=MIN_WORDS)
    p.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    p.add_argument("--class-weights", default="1.5,1.0", help="Comma-separated [human,AI] CE weights")
    p.add_argument("--dann-lambda-max", type=float, default=DANN_LAMBDA_MAX)
    p.add_argument("--disable-dann", action="store_true")
    p.add_argument("--balance", action="store_true", help="Downsample majority class on train split")
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--max-val-samples", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=-1, help="Cap steps (e.g. sanity check)")
    p.add_argument("--eval-strategy", default="epoch", choices=["epoch", "steps", "no"])
    p.add_argument("--eval-steps", type=int, default=200)
    p.add_argument("--logging-steps", type=int, default=50)
    p.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp32", "fp16"])
    p.add_argument("--cuda-mem-fraction", type=float, default=0.85)
    p.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 4)
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--no-tar", action="store_true")
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    cw = tuple(float(x.strip()) for x in args.class_weights.split(","))
    if len(cw) != 2:
        raise ValueError(f"--class-weights must have 2 floats, got {args.class_weights}")

    print("=" * 70)
    print("DeBERTa v6 Binary + DANN Training (STATUS.md aligned)")
    print("=" * 70)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = False
    use_fp16 = False
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        if 0.0 < args.cuda_mem_fraction <= 1.0:
            torch.cuda.set_per_process_memory_fraction(args.cuda_mem_fraction, device=0)
            print(f"CUDA memory fraction capped at {args.cuda_mem_fraction:.2f}")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        bf16_ok = torch.cuda.is_bf16_supported()
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB, bf16_supported={bf16_ok})")
        if args.precision == "auto":
            use_bf16 = bf16_ok
        elif args.precision == "bf16":
            use_bf16 = True
        elif args.precision == "fp16":
            print("WARNING: fp16 with DeBERTa-v3 can overflow (Pitfall #1)!")
            use_fp16 = True
    else:
        print("WARNING: No GPU detected -- training will be extremely slow")

    print(f"Precision: bf16={use_bf16}, fp16={use_fp16}, fp32={not use_bf16 and not use_fp16}")
    print(f"Class weights [human, AI]: {cw}")
    print(f"MAX_LEN={args.max_len}, EPOCHS={args.epochs}, patience={args.patience}")

    # ── Load datasets ─────────────────────────────────────────────────

    if args.train_file and args.val_file:
        print("\nLoading explicit train/val splits:")
        print(f"  Train: {args.train_file}")
        print(f"  Val:   {args.val_file}")
        train_data, _ = load_jsonl_dataset(args.train_file, min_words=args.min_words)
        val_data, _ = load_jsonl_dataset(args.val_file, min_words=args.min_words)
        if args.balance:
            train_data = balance_classes(train_data, seed=args.seed)
    else:
        dataset_path = args.dataset
        if dataset_path is None:
            for candidate in (DATASET_V6, DATASET_V4):
                if os.path.exists(candidate):
                    dataset_path = candidate
                    break
        if dataset_path is None or not os.path.exists(dataset_path):
            raise FileNotFoundError(
                "No dataset found. Pass --train-file/--val-file or --dataset."
            )
        print(f"\nLoading single dataset: {dataset_path}")
        samples, _ = load_jsonl_dataset(dataset_path, min_words=args.min_words)
        if args.balance:
            samples = balance_classes(samples, seed=args.seed)
        train_data, val_data = train_test_split(
            samples,
            test_size=0.1,
            random_state=args.seed,
            stratify=[s["label"] for s in samples],
        )

    rng = random.Random(args.seed)
    if args.max_train_samples and len(train_data) > args.max_train_samples:
        by_lbl = {0: [s for s in train_data if s["label"] == 0], 1: [s for s in train_data if s["label"] == 1]}
        half = args.max_train_samples // 2
        rng.shuffle(by_lbl[0])
        rng.shuffle(by_lbl[1])
        train_data = by_lbl[0][:half] + by_lbl[1][: args.max_train_samples - half]
        rng.shuffle(train_data)
    if args.max_val_samples and len(val_data) > args.max_val_samples:
        by_lbl = {0: [s for s in val_data if s["label"] == 0], 1: [s for s in val_data if s["label"] == 1]}
        half = args.max_val_samples // 2
        rng.shuffle(by_lbl[0])
        rng.shuffle(by_lbl[1])
        val_data = by_lbl[0][:half] + by_lbl[1][: args.max_val_samples - half]
        rng.shuffle(val_data)

    print(f"\n  Train: {len(train_data)} | Val: {len(val_data)}")
    print(f"  Train class counts: {dict(Counter(s['label'] for s in train_data))}")
    print(f"  Val class counts:   {dict(Counter(s['label'] for s in val_data))}")
    print("  Train 8 macro domains (DANN-active):")
    for name in MACRO_DOMAINS:
        idx = MACRO_DOMAIN_TO_IDX[name]
        c_h = sum(1 for s in train_data if s["domain_label"] == idx and s["label"] == 0)
        c_a = sum(1 for s in train_data if s["domain_label"] == idx and s["label"] == 1)
        print(f"    [{idx}] {name:16s}: {c_h:6d} human | {c_a:6d} AI")
    excl_h = sum(1 for s in train_data if s["domain_label"] < 0 and s["label"] == 0)
    excl_a = sum(1 for s in train_data if s["domain_label"] < 0 and s["label"] == 1)
    print(f"    [-1] excluded_dann   : {excl_h:6d} human | {excl_a:6d} AI")

    # ── Tokenize ──────────────────────────────────────────────────────

    print(f"\nLoading tokenizer: {args.base_model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=False)

    val_ds_raw = Dataset.from_dict({
        "text": [s["text"] for s in val_data],
        "label": [s["label"] for s in val_data],
    })

    train_ds = Dataset.from_list([
        {"text": s["text"], "labels": s["label"], "domain_labels": s["domain_label"]}
        for s in train_data
    ])
    val_ds = Dataset.from_list([
        {"text": s["text"], "labels": s["label"], "domain_labels": s["domain_label"]}
        for s in val_data
    ])

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_len)

    tok_procs = 1 if os.name == "nt" else 4
    train_ds = train_ds.map(tokenize, batched=True, remove_columns=["text"], num_proc=tok_procs)
    val_ds = val_ds.map(tokenize, batched=True, remove_columns=["text"], num_proc=tok_procs)

    collator = DANNDataCollator(tokenizer=tokenizer)

    # ── Model ─────────────────────────────────────────────────────────

    active_domains = len({s["domain_label"] for s in train_data if s["domain_label"] >= 0})
    num_domains = 0 if args.disable_dann or active_domains < 2 else len(MACRO_DOMAINS)

    print(f"\nLoading model: {args.base_model} (binary, DANN domains={num_domains})...")
    model = DeBERTaDANN(
        model_name=args.base_model,
        num_labels=2,
        num_domains=num_domains,
        class_weights=cw,
    )
    if not args.no_grad_ckpt:
        ckpt_kwargs = {"use_reentrant": False}
        if hasattr(model.encoder, "activation_checkpointing_enable"):
            try:
                model.encoder.activation_checkpointing_enable(gradient_checkpointing_kwargs=ckpt_kwargs)
            except TypeError:
                model.encoder.activation_checkpointing_enable()
        else:
            try:
                model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs=ckpt_kwargs)
            except TypeError:
                model.encoder.gradient_checkpointing_enable()

    param_dtypes = sorted({str(p.dtype) for p in model.parameters()})
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  {n_params:,} total parameters ({n_trainable:,} trainable), dtypes={param_dtypes}")
    if param_dtypes != ["torch.float32"]:
        raise RuntimeError(f"Expected float32 master weights for DeBERTa-v3, got {param_dtypes}")
    print(f"  Gradient checkpointing: {'OFF' if args.no_grad_ckpt else 'ON (use_reentrant=False)'}")
    print(f"  DANN: {'ON (lambda_max=' + str(args.dann_lambda_max) + ')' if model.use_dann else 'OFF'}")

    # ── Training args ─────────────────────────────────────────────────

    os.makedirs(args.output_dir, exist_ok=True)
    effective_batch = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, math.ceil(len(train_ds) / effective_batch))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    print("\nTraining config:")
    print(f"  Epochs: {args.epochs}, max_steps: {args.max_steps}")
    print(f"  Effective batch: {args.batch_size} x {args.grad_accum} = {effective_batch}")
    print(f"  LR: {args.lr}, Warmup: {args.warmup_ratio} ({warmup_steps} steps), Weight decay: 0.01")
    print(f"  Steps/epoch: ~{steps_per_epoch}, Total: ~{total_steps}")

    eval_strat = args.eval_strategy
    save_strat = "no" if args.max_steps > 0 else eval_strat
    load_best = save_strat != "no"

    ta_kwargs = dict(
        output_dir=args.output_dir,
        seed=args.seed,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        max_grad_norm=1.0,
        eval_strategy=eval_strat,
        eval_steps=args.eval_steps if eval_strat == "steps" else None,
        save_strategy=save_strat,
        save_steps=args.eval_steps if save_strat == "steps" else None,
        save_total_limit=2,
        save_safetensors=True,
        load_best_model_at_end=load_best,
        metric_for_best_model="selection_score",
        greater_is_better=True,
        label_names=["labels"],
        logging_steps=args.logging_steps,
        fp16=use_fp16,
        bf16=use_bf16,
        report_to="none",
        dataloader_num_workers=args.num_workers,
        remove_unused_columns=False,
    )
    # Only pass kwargs accepted by installed transformers version
    valid_params = set(inspect.signature(TrainingArguments.__init__).parameters)
    ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in valid_params}
    training_args = TrainingArguments(**ta_kwargs)

    def compute_metrics(pred_output):
        logits, labels = pred_output
        if isinstance(logits, tuple):
            logits = logits[0]
        return compute_binary_metrics(logits, labels, temperature=1.0)

    callbacks = []
    if load_best and args.patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.patience))

    trainer = DANNTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
        total_steps=total_steps,
        dann_lambda_max=args.dann_lambda_max,
    )

    # ── Train ─────────────────────────────────────────────────────────

    print("\nStarting training...")
    t0 = time.time()
    train_result = trainer.train()
    elapsed = time.time() - t0
    train_loss = float(train_result.training_loss)
    print(f"\nTraining done in {elapsed:.0f}s ({elapsed / 60:.1f} min), avg train_loss={train_loss:.4f}")
    if math.isnan(train_loss) or math.isinf(train_loss):
        raise RuntimeError(f"Training diverged! train_loss={train_loss}")

    if device == "cuda":
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"Peak CUDA memory allocated: {peak_gb:.2f} GB")
    else:
        peak_gb = 0.0

    # ── Evaluate at T=1.0 & T=2.0 ─────────────────────────────────────

    model_eval = model.to(device).float()
    preds_t1, _, labels_arr, raw_logits = evaluate_with_temperature(
        model_eval, val_ds_raw, tokenizer, device, temperature=1.0,
        max_len=args.max_len, batch_size=args.eval_batch_size,
    )
    metrics_t1 = compute_binary_metrics(raw_logits, labels_arr, temperature=1.0)
    metrics_t2 = compute_binary_metrics(raw_logits, labels_arr, temperature=2.0)

    print("\n--- Validation Metrics (T=1.0) ---")
    print(classification_report(labels_arr, preds_t1, target_names=LABEL_NAMES_V6, digits=4))
    print(json.dumps(metrics_t1, indent=2))

    print("\n--- Validation Metrics (T=2.0, production config) ---")
    print(json.dumps(metrics_t2, indent=2))

    if args.max_steps <= 0 and metrics_t1["auroc"] < 0.65:
        raise RuntimeError(
            f"Validation AUROC collapsed ({metrics_t1['auroc']:.4f} < 0.65)! "
            "Refusing to export collapsed checkpoint."
        )

    # ── Export HF-compatible model with exact parity verification ─────

    max_diff = export_compat_model(model_eval, tokenizer, args.output_dir, args.max_len, device)

    # Save structured metrics JSON
    summary = {
        "base_model": args.base_model,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "precision": "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32"),
        "max_len": args.max_len,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch": effective_batch,
        "lr": args.lr,
        "class_weights": list(cw),
        "early_stopping_patience": args.patience,
        "dann_enabled": bool(model.use_dann),
        "dann_lambda_max": args.dann_lambda_max if model.use_dann else 0.0,
        "macro_domains": MACRO_DOMAINS,
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "train_time_sec": round(elapsed, 2),
        "peak_cuda_gb": round(peak_gb, 3),
        "train_loss": round(train_loss, 5),
        "global_step": int(trainer.state.global_step),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": float(trainer.state.best_metric) if trainer.state.best_metric is not None else None,
        "export_parity_max_abs_diff": max_diff,
        "val_metrics_T1": metrics_t1,
        "val_metrics_T2": metrics_t2,
        "log_history": trainer.state.log_history,
        "recommended_max_length": args.max_len,
        "recommended_temperature": 2.0,
    }
    metrics_path = os.path.join(args.output_dir, "training_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved training metrics to {metrics_path}")

    # ── Sanity tests on reloaded HF model ─────────────────────────────

    print(f"\n{'=' * 70}")
    print("Sanity Tests (reloaded AutoModelForSequenceClassification)")
    print(f"{'=' * 70}")
    reloaded = _load_pretrained_fp32(
        AutoModelForSequenceClassification, args.output_dir
    ).to(device).float()
    reloaded.eval()
    run_sanity_tests(reloaded, tokenizer, device, args.max_len, temperatures=[1.0, 2.0])

    # ── Optional archive ──────────────────────────────────────────────

    if not args.no_tar:
        tar_path = os.path.join(os.path.dirname(os.path.abspath(args.output_dir)), "detector_v6.tar.gz")
        print(f"\nPackaging {args.output_dir} -> {tar_path}")
        with tarfile.open(tar_path, "w:gz") as tar:
            tar.add(args.output_dir, arcname=os.path.basename(args.output_dir))
        print(f"  Archive size: {os.path.getsize(tar_path) / (1024 ** 3):.2f} GB")

    print(f"\n{'=' * 70}")
    print(f"DONE. Model saved to {args.output_dir}")
    print(f"Training time: {elapsed / 60:.1f} min")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
