#!/usr/bin/env python3
"""Standalone holdout + red-team evaluator for AI Text X-Ray DeBERTa models.

Supports BOTH legacy 4-class checkpoints (v4/v5: human, ai, ai_polished,
human_polished) and new binary checkpoints (v6: human, ai) so baseline vs
retrained models can be compared apples-to-apples on the exact same data.

Evaluates:
  1. Independent leak-free holdout JSONL (overall + student_essay + esl +
     general_human + per-AI-model breakdown)
  2. Red-team human false positive cases extracted directly from
     tests/test_redteam.py (12 TestFalsePositiveGauntlet + 3 human edge cases = 15)
  3. Full FPR suite extracted directly from tests/test_fpr.py (HUMAN_SAMPLES)
  4. AI coverage & red-team bypass cases from tests/test_redteam.py

Also supports optional threshold calibration strictly on a separate --val-file
(NEVER touching holdout for threshold selection).
"""

import argparse
import ast
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _extract_string_arg(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _extract_string_arg(node.left)
        right = _extract_string_arg(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def extract_redteam_cases(test_path: Path) -> Dict[str, List[Tuple[str, str]]]:
    """Parse tests/test_redteam.py via AST to extract exact test texts."""
    tree = ast.parse(test_path.read_text(encoding="utf-8"))
    out: Dict[str, List[Tuple[str, str]]] = {
        "fp_gauntlet": [],
        "edge_human": [],
        "ai_style": [],
        "rt_bypass": [],
    }
    edge_human_names = {
        "test_edge_all_caps",
        "test_edge_heavy_punctuation",
        "test_edge_numbers_heavy",
        "test_edge_unicode_emoji",
    }

    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        bucket = None
        if node.name == "TestFalsePositiveGauntlet":
            bucket = "fp_gauntlet"
        elif node.name == "TestEdgeCases":
            bucket = "edge_human"
        elif node.name == "TestAIStyleCoverage":
            bucket = "ai_style"
        elif node.name == "TestRedTeamBypass":
            bucket = "rt_bypass"
        if bucket is None:
            continue

        for item in node.body:
            if not isinstance(item, ast.FunctionDef):
                continue
            if bucket == "edge_human" and item.name not in edge_human_names:
                continue
            for sub in ast.walk(item):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "get_fused":
                    if sub.args:
                        text = _extract_string_arg(sub.args[0])
                        if text:
                            out[bucket].append((item.name, text))
                            break
    return out


def extract_fpr_suite(test_path: Path) -> List[Tuple[str, str]]:
    """Parse HUMAN_SAMPLES dict from tests/test_fpr.py via AST."""
    tree = ast.parse(test_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "HUMAN_SAMPLES":
                    data = ast.literal_eval(node.value)
                    return list(data.items())
    return []


def score_texts(
    model,
    tokenizer,
    texts: List[str],
    device: str,
    max_len: int,
    batch_size: int = 16,
    temperature: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (raw_logits, p_ai_probs, logit_gaps) for a list of texts."""
    num_labels = getattr(model.config, "num_labels", 2)
    if not texts:
        return np.zeros((0, num_labels), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    all_logits = []
    model.eval()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits.float().cpu()
            all_logits.append(logits)

    raw_logits = torch.cat(all_logits, dim=0).numpy()
    scaled = torch.tensor(raw_logits, dtype=torch.float32) / temperature
    probs = torch.softmax(scaled, dim=-1).numpy()

    if num_labels == 2:
        p_ai = probs[:, 1]
        gaps = np.abs(raw_logits[:, 1] - raw_logits[:, 0])
    elif num_labels == 4:
        p_ai = probs[:, 1] + probs[:, 2]
        ai_l = raw_logits[:, 1] + raw_logits[:, 2]
        hu_l = raw_logits[:, 0] + raw_logits[:, 3]
        gaps = np.abs(ai_l - hu_l)
    else:
        raise ValueError(f"Unsupported num_labels={num_labels}")
    return raw_logits, p_ai, gaps


def summarize_binary(y_true: np.ndarray, p_ai: np.ndarray, threshold: float = 0.5) -> Dict[str, object]:
    preds = (p_ai >= threshold).astype(int)
    h_mask = y_true == 0
    a_mask = y_true == 1
    human_fp = int((preds[h_mask] == 1).sum())
    human_n = int(h_mask.sum())
    ai_tp = int((preds[a_mask] == 1).sum())
    ai_n = int(a_mask.sum())

    res: Dict[str, object] = {
        "n_total": int(len(y_true)),
        "n_human": human_n,
        "n_ai": ai_n,
        "threshold": round(float(threshold), 4),
        "human_fp": human_fp,
        "human_fpr": round(human_fp / human_n, 4) if human_n else None,
        "ai_tp": ai_tp,
        "ai_tpr": round(ai_tp / ai_n, 4) if ai_n else None,
        "accuracy": round(float(accuracy_score(y_true, preds)), 4) if len(y_true) else None,
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4) if ai_n else None,
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4) if ai_n else None,
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4) if (ai_n and human_n) else None,
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4) if (ai_n and human_n) else None,
    }
    if human_n and ai_n:
        res["auroc"] = round(float(roc_auc_score(y_true, p_ai)), 4)
    else:
        res["auroc"] = None
    return res


def calibrate_threshold_on_val(y_val: np.ndarray, p_val: np.ndarray, target_fpr: float = 0.04) -> float:
    """Choose lowest threshold achieving val human FPR <= target_fpr (maximizing TPR)."""
    human_scores = np.sort(p_val[y_val == 0])
    if len(human_scores) == 0:
        return 0.5
    q_idx = min(len(human_scores) - 1, int(np.floor((1.0 - target_fpr) * len(human_scores))))
    thr = float(human_scores[q_idx]) + 1e-4
    return float(np.clip(thr, 0.5, 0.99))


def main():
    p = argparse.ArgumentParser(description="Evaluate DeBERTa model on holdout + redteam suites")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--holdout", required=True)
    p.add_argument("--val-file", default=None, help="Optional val JSONL for leak-free threshold calibration")
    p.add_argument("--repo-root", default=None, help="Repo root containing tests/test_redteam.py and tests/test_fpr.py")
    p.add_argument("--max-len", type=int, default=None, help="Override max_length (default: 768 for 2-label, 512 for 4-label)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--temperatures", default="1.0,2.0")
    p.add_argument("--target-val-fpr", type=float, default=0.04)
    p.add_argument("--output-json", required=True)
    p.add_argument("--label", default=None, help="Friendly model label for report")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.85, device=0)

    print(f"Loading model from {args.model_dir} on {device}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=False)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    import inspect
    load_kwargs = {}
    fp_params = set(inspect.signature(AutoModelForSequenceClassification.from_pretrained).parameters)
    if "dtype" in fp_params:
        load_kwargs["dtype"] = torch.float32
    elif "torch_dtype" in fp_params:
        load_kwargs["torch_dtype"] = torch.float32
    if "use_kernels" in fp_params:
        load_kwargs["use_kernels"] = False
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_dir, **load_kwargs
    ).to(device).float()
    model.eval()
    num_labels = getattr(model.config, "num_labels", 2)
    max_len = args.max_len if args.max_len is not None else (768 if num_labels == 2 else 512)
    model_label = args.label or os.path.basename(os.path.abspath(args.model_dir))
    print(f"  Model: {model_label} | num_labels={num_labels} | max_len={max_len}")

    holdout_rows = load_jsonl(args.holdout)
    h_texts = [r["text"] for r in holdout_rows]
    h_labels = np.array([1 if int(r["label"]) in (1, 2) else 0 for r in holdout_rows])
    print(f"Holdout loaded: {len(holdout_rows)} ({(h_labels == 0).sum()} human, {(h_labels == 1).sum()} AI)")

    val_rows = load_jsonl(args.val_file) if args.val_file and os.path.exists(args.val_file) else None
    repo_root = Path(args.repo_root) if args.repo_root else Path(__file__).resolve().parent.parent
    rt_path = repo_root / "tests" / "test_redteam.py"
    fpr_path = repo_root / "tests" / "test_fpr.py"

    rt_cases = extract_redteam_cases(rt_path) if rt_path.exists() else {}
    fpr_suite = extract_fpr_suite(fpr_path) if fpr_path.exists() else []
    print(
        f"Loaded test suites: redteam fp_gauntlet={len(rt_cases.get('fp_gauntlet', []))}, "
        f"edge_human={len(rt_cases.get('edge_human', []))}, "
        f"ai_style={len(rt_cases.get('ai_style', []))}, "
        f"rt_bypass={len(rt_cases.get('rt_bypass', []))}, "
        f"fpr_suite={len(fpr_suite)}"
    )

    temps = [float(t.strip()) for t in args.temperatures.split(",")]
    h_raw, _, _ = score_texts(model, tokenizer, h_texts, device, max_len, args.batch_size, temperature=1.0)
    v_raw = None
    v_labels = None
    if val_rows:
        v_texts = [r["text"] for r in val_rows]
        v_labels = np.array([1 if int(r["label"]) in (1, 2) else 0 for r in val_rows])
        v_raw, _, _ = score_texts(model, tokenizer, v_texts, device, max_len, args.batch_size, temperature=1.0)

    def _p_ai_from_logits(raw_logits: np.ndarray, temp: float) -> np.ndarray:
        probs = torch.softmax(torch.tensor(raw_logits, dtype=torch.float32) / temp, dim=-1).numpy()
        return probs[:, 1] if num_labels == 2 else (probs[:, 1] + probs[:, 2])

    rt_15_human = rt_cases.get("fp_gauntlet", []) + rt_cases.get("edge_human", [])[:3]
    rt_16_human = rt_cases.get("fp_gauntlet", []) + rt_cases.get("edge_human", [])

    def _eval_text_list(items: List[Tuple[str, str]], temp: float, threshold: float, expect_ai: bool) -> dict:
        if not items:
            return {"n": 0, "errors": 0, "details": []}
        raw, _, gaps = score_texts(
            model, tokenizer, [t for _, t in items], device, max_len, args.batch_size, temperature=1.0
        )
        probs = _p_ai_from_logits(raw, temp)
        details = []
        errors = 0
        for (name, _), prob, gap in zip(items, probs, gaps):
            pred_ai = bool(prob >= threshold)
            is_err = (not pred_ai) if expect_ai else pred_ai
            if is_err:
                errors += 1
            details.append({
                "name": name,
                "ai_prob": round(float(prob), 4),
                "logit_gap": round(float(gap), 3),
                "pred": "ai" if pred_ai else "human",
            })
        return {"n": len(items), "errors": errors, "error_rate": round(errors / len(items), 4), "details": details}

    results_by_temp: Dict[str, dict] = {}
    for temp in temps:
        p_ai_h = _p_ai_from_logits(h_raw, temp)
        overall = summarize_binary(h_labels, p_ai_h, threshold=0.5)

        slice_metrics: Dict[str, dict] = {}
        by_slice: Dict[str, List[int]] = defaultdict(list)
        by_model: Dict[str, List[int]] = defaultdict(list)
        by_domain: Dict[str, List[int]] = defaultdict(list)
        for i, r in enumerate(holdout_rows):
            sl = r.get("holdout_slice") or r.get("macro_domain") or r.get("domain") or "unknown"
            by_slice[sl].append(i)
            dm = r.get("macro_domain") or r.get("domain") or "unknown"
            by_domain[dm].append(i)
            if h_labels[i] == 1:
                mdl = r.get("model") or r.get("source") or "unknown_ai"
                by_model[mdl].append(i)

        for sl, idxs in sorted(by_slice.items()):
            idx_arr = np.array(idxs)
            slice_metrics[sl] = summarize_binary(h_labels[idx_arr], p_ai_h[idx_arr], threshold=0.5)

        domain_metrics: Dict[str, dict] = {}
        for dm, idxs in sorted(by_domain.items()):
            idx_arr = np.array(idxs)
            domain_metrics[dm] = summarize_binary(h_labels[idx_arr], p_ai_h[idx_arr], threshold=0.5)

        model_metrics: Dict[str, dict] = {}
        for mdl, idxs in sorted(by_model.items()):
            idx_arr = np.array(idxs)
            model_metrics[mdl] = {
                "n": int(len(idx_arr)),
                "ai_tpr": round(float((p_ai_h[idx_arr] >= 0.5).mean()), 4),
                "mean_ai_prob": round(float(p_ai_h[idx_arr].mean()), 4),
            }

        rt_15_res = _eval_text_list(rt_15_human, temp, 0.5, expect_ai=False)
        rt_16_res = _eval_text_list(rt_16_human, temp, 0.5, expect_ai=False)
        fpr_res = _eval_text_list(fpr_suite, temp, 0.5, expect_ai=False)
        ai_cov_res = _eval_text_list(rt_cases.get("ai_style", []), temp, 0.5, expect_ai=True)
        rt_byp_res = _eval_text_list(rt_cases.get("rt_bypass", []), temp, 0.5, expect_ai=True)

        entry = {
            "temperature": temp,
            "threshold": 0.5,
            "holdout_overall": overall,
            "holdout_by_slice": slice_metrics,
            "holdout_by_macro_domain": domain_metrics,
            "holdout_ai_by_model": model_metrics,
            "redteam_15_human_fp": {"fp": rt_15_res["errors"], "n": rt_15_res["n"], "details": rt_15_res["details"]},
            "redteam_16_human_fp": {"fp": rt_16_res["errors"], "n": rt_16_res["n"]},
            "test_fpr_suite": {"fp": fpr_res["errors"], "n": fpr_res["n"], "fpr": fpr_res.get("error_rate")},
            "redteam_ai_style_fn": {"fn": ai_cov_res["errors"], "n": ai_cov_res["n"], "tpr": round(1 - ai_cov_res.get("error_rate", 0), 4)},
            "redteam_bypass_fn": {"fn": rt_byp_res["errors"], "n": rt_byp_res["n"], "tpr": round(1 - rt_byp_res.get("error_rate", 0), 4)},
        }

        if v_raw is not None and v_labels is not None:
            p_ai_v = _p_ai_from_logits(v_raw, temp)
            cal_thr = calibrate_threshold_on_val(v_labels, p_ai_v, target_fpr=args.target_val_fpr)
            cal_rt15 = _eval_text_list(rt_15_human, temp, cal_thr, expect_ai=False)
            cal_fpr = _eval_text_list(fpr_suite, temp, cal_thr, expect_ai=False)
            entry["val_calibrated"] = {
                "target_val_fpr": args.target_val_fpr,
                "threshold": round(cal_thr, 4),
                "val_metrics": summarize_binary(v_labels, p_ai_v, threshold=cal_thr),
                "holdout_overall": summarize_binary(h_labels, p_ai_h, threshold=cal_thr),
                "holdout_by_slice": {
                    sl: summarize_binary(h_labels[np.array(idxs)], p_ai_h[np.array(idxs)], threshold=cal_thr)
                    for sl, idxs in sorted(by_slice.items())
                },
                "redteam_15_human_fp": {"fp": cal_rt15["errors"], "n": cal_rt15["n"]},
                "test_fpr_suite": {"fp": cal_fpr["errors"], "n": cal_fpr["n"], "fpr": cal_fpr.get("error_rate")},
            }

        results_by_temp[f"T={temp}"] = entry

    output = {
        "model_label": model_label,
        "model_dir": os.path.abspath(args.model_dir),
        "num_labels": num_labels,
        "max_len": max_len,
        "holdout_file": os.path.abspath(args.holdout),
        "results": results_by_temp,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\n{'=' * 72}")
    print(f"EVALUATION SUMMARY: {model_label} ({num_labels}-class, max_len={max_len})")
    print(f"{'=' * 72}")
    for key, r in results_by_temp.items():
        ov = r["holdout_overall"]
        print(f"\n[{key}, thr=0.50]")
        print(
            f"  Holdout overall: FPR={ov['human_fpr']:.4f} ({ov['human_fp']}/{ov['n_human']}), "
            f"TPR={ov['ai_tpr']:.4f} ({ov['ai_tp']}/{ov['n_ai']}), "
            f"F1={ov['f1']:.4f}, MacroF1={ov['macro_f1']:.4f}, AUROC={ov['auroc']:.4f}"
        )
        for sl, sm in r["holdout_by_slice"].items():
            if sm["n_human"] > 0 and sm["n_ai"] == 0:
                print(f"    slice[{sl:18s}]: human FPR={sm['human_fpr']:.4f} ({sm['human_fp']}/{sm['n_human']})")
            elif sm["n_ai"] > 0 and sm["n_human"] == 0:
                print(f"    slice[{sl:18s}]: AI    TPR={sm['ai_tpr']:.4f} ({sm['ai_tp']}/{sm['n_ai']})")
            else:
                print(f"    slice[{sl:18s}]: FPR={sm['human_fpr']} TPR={sm['ai_tpr']} F1={sm['f1']}")
        print(
            f"  Red-team 15 FP: {r['redteam_15_human_fp']['fp']}/{r['redteam_15_human_fp']['n']} | "
            f"test_fpr.py FP: {r['test_fpr_suite']['fp']}/{r['test_fpr_suite']['n']} | "
            f"AI style TPR: {r['redteam_ai_style_fn']['tpr']:.2%} | "
            f"RT bypass TPR: {r['redteam_bypass_fn']['tpr']:.2%}"
        )
        if "val_calibrated" in r:
            vc = r["val_calibrated"]
            cov = vc["holdout_overall"]
            print(
                f"  [Val-calibrated thr={vc['threshold']:.3f}] "
                f"Holdout FPR={cov['human_fpr']:.4f} TPR={cov['ai_tpr']:.4f} F1={cov['f1']:.4f} | "
                f"RT15 FP={vc['redteam_15_human_fp']['fp']}/{vc['redteam_15_human_fp']['n']} | "
                f"FPR49 FP={vc['test_fpr_suite']['fp']}/{vc['test_fpr_suite']['n']}"
            )
    print(f"\nSaved JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
