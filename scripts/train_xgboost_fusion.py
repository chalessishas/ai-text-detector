#!/usr/bin/env python3
"""Train XGBoost meta-learner for 4-signal fusion (leak-free OOD protocol).

Addresses STATUS.md C2 (prevent circular validation on DeBERTa training data)
and H4 (scale OOD training data beyond 453 samples with CLI control).

Usage:
    python3 scripts/train_xgboost_fusion.py --data data_ood_xgboost.jsonl --max-samples 2000
    python3 scripts/train_xgboost_fusion.py --data ood_train.jsonl --holdout ood_holdout.jsonl

Requires:
    - Detection server running on --server (default http://127.0.0.1:5001/analyze)
    - Out-of-domain JSONL dataset disjoint from DeBERTa's training set
    - xgboost (or scikit-learn fallback) installed
"""
import argparse
import json
import os
import pickle
import random
import sys
import time
import urllib.request

import numpy as np

DEFAULT_SERVER = "http://127.0.0.1:5001/analyze"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(SCRIPT_DIR, "..")
FEATURE_NAMES = ["deb_ai", "lr_ai", "stat_score", "ppl_val", "top10", "mean_ent"]


def analyze(text, server=DEFAULT_SERVER, retries=3):
    """Get detection signals from the running server with retry."""
    data = json.dumps({"text": text}).encode()
    for attempt in range(retries):
        req = urllib.request.Request(server, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read())
        except Exception:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                return None
    return None


def extract_features(result):
    """Extract 6 continuous features for fusion meta-learner."""
    clf = result.get("classification", {})
    ppl_stats = result.get("perplexity_stats") or {}

    deb_ai = clf.get("ai_score", 50)
    ppl_val = ppl_stats.get("perplexity")
    top10 = ppl_stats.get("top10_pct")
    mean_ent = ppl_stats.get("mean_entropy")
    lr_ai = ppl_stats.get("lr_ai_probability", 50)

    if ppl_val is None or top10 is None or mean_ent is None:
        return None  # PPL not computed, skip

    fused = result.get("fused", {})
    stat_score = fused.get("stat_score")
    if stat_score is None:
        signal_src = fused.get("signal_source", "")
        stat_score = 50
        if "stat=" in signal_src:
            try:
                stat_score = int(signal_src.split("stat=")[1].split(")")[0].split(",")[0])
            except (ValueError, IndexError):
                pass

    return [float(deb_ai), float(lr_ai), float(stat_score), float(ppl_val), float(top10), float(mean_ent)]


def load_jsonl_ood(path, max_samples=2000, seed=42):
    """Load balanced human/AI texts from an OOD JSONL file."""
    samples = {"human": [], "ai": []}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = str(obj.get("text", "")).strip()
            if len(text) < 100:
                continue
            label = obj.get("label")
            label_name = obj.get("label_name", "")
            is_human = label in (0, 3, "human", "human_polished") or label_name in ("human", "human_polished")
            is_ai = label in (1, 2, "ai", "ai_polished") or label_name in ("ai", "ai_polished")
            if is_human:
                samples["human"].append(text)
            elif is_ai:
                samples["ai"].append(text)

    n = min(len(samples["human"]), len(samples["ai"]), max_samples // 2)
    if n < 20:
        raise ValueError(
            f"Insufficient balanced OOD samples in {path}: "
            f"{len(samples['human'])} human, {len(samples['ai'])} AI (need >= 20 each)."
        )
    rng = random.Random(seed)
    return rng.sample(samples["human"], n), rng.sample(samples["ai"], n)


def collect_features(human_texts, ai_texts, server):
    X, y = [], []
    for label_val, name, texts in [(0, "Human", human_texts), (1, "AI", ai_texts)]:
        for i, text in enumerate(texts):
            result = analyze(text[:5000], server=server)
            if result is None:
                continue
            feats = extract_features(result)
            if feats is None:
                continue
            X.append(feats)
            y.append(label_val)
            if (i + 1) % 50 == 0 or (i + 1) == len(texts):
                print(f"  {name}: {i + 1}/{len(texts)} (valid={sum(v == label_val for v in y)})")
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description="Train leak-free XGBoost fusion meta-learner")
    parser.add_argument("--data", default=os.path.join(PROJECT_DIR, "data_ood_xgboost.jsonl"),
                        help="OOD JSONL disjoint from DeBERTa training set")
    parser.add_argument("--holdout", default=None,
                        help="Optional independent holdout JSONL for unbiased FPR/TPR check")
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--output", default=os.path.join(PROJECT_DIR, "models", "xgboost_fusion.pkl"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-in-domain-fallback", action="store_true",
                        help="Explicitly allow falling back to dataset_v4.jsonl (NOT recommended — C2)")
    args = parser.parse_args()

    print("=" * 60)
    print("XGBoost Fusion Meta-Learner Training (Leak-Free OOD)")
    print("=" * 60)

    data_path = args.data
    if not os.path.exists(data_path):
        if args.allow_in_domain_fallback:
            for name in ("dataset_v4.jsonl", "dataset_v3.jsonl", "dataset.jsonl"):
                cand = os.path.join(PROJECT_DIR, name)
                if os.path.exists(cand):
                    print(f"WARNING: Falling back to in-domain {name} (risk of C2 circular bias!)")
                    data_path = cand
                    break
        if not os.path.exists(data_path):
            print(f"ERROR: OOD dataset not found at {data_path}.", file=sys.stderr)
            print("Provide an OOD JSONL disjoint from DeBERTa training via --data.", file=sys.stderr)
            sys.exit(1)

    human_texts, ai_texts = load_jsonl_ood(data_path, max_samples=args.max_samples, seed=args.seed)
    print(f"Loaded {len(human_texts)} human + {len(ai_texts)} AI OOD samples from {data_path}")

    X, y = collect_features(human_texts, ai_texts, server=args.server)
    print(f"\nCollected {len(X)} valid samples ({int((y == 0).sum())} human, {int((y == 1).sum())} AI)")
    if len(X) < 40:
        print("ERROR: Too few valid samples collected from server.", file=sys.stderr)
        sys.exit(1)

    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    try:
        from xgboost import XGBClassifier
        model = XGBClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            scale_pos_weight=0.75,  # slightly favor lower human FPR
            random_state=args.seed,
            eval_metric="logloss",
        )
        model_kind = "XGBClassifier"
    except Exception:
        from sklearn.ensemble import GradientBoostingClassifier
        model = GradientBoostingClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.8,
            random_state=args.seed,
        )
        model_kind = "GradientBoostingClassifier"
    print(f"Using {model_kind}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    print(f"\n5-fold stratified CV accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
    print(f"  Per-fold: {[f'{s:.4f}' for s in scores]}")

    model.fit(X, y)

    print("\nFeature importances:")
    for name, imp in sorted(zip(FEATURE_NAMES, model.feature_importances_), key=lambda x: -x[1]):
        print(f"  {name:15s}: {imp:.3f}")

    holdout_metrics = None
    if args.holdout and os.path.exists(args.holdout):
        h_hu, h_ai = load_jsonl_ood(args.holdout, max_samples=args.max_samples, seed=args.seed)
        Xh, yh = collect_features(h_hu, h_ai, server=args.server)
        probs = model.predict_proba(Xh)[:, 1]
        preds = (probs >= 0.5).astype(int)
        fpr = float((preds[yh == 0] == 1).mean())
        tpr = float((preds[yh == 1] == 1).mean())
        auroc = float(roc_auc_score(yh, probs))
        holdout_metrics = {"n": len(Xh), "human_fpr": round(fpr, 4), "ai_tpr": round(tpr, 4), "auroc": round(auroc, 4)}
        print(f"\nHoldout evaluation ({len(Xh)} samples): FPR={fpr:.4f}, TPR={tpr:.4f}, AUROC={auroc:.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump({
            "model": model,
            "model_kind": model_kind,
            "accuracy": round(float(scores.mean()), 4),
            "cv_std": round(float(scores.std()), 4),
            "feature_names": FEATURE_NAMES,
            "n_samples": int(len(X)),
            "data_source": os.path.basename(data_path),
            "holdout_metrics": holdout_metrics,
        }, f)
    print(f"\nModel saved to {args.output}")


if __name__ == "__main__":
    main()
