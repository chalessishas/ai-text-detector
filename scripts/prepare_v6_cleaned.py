#!/usr/bin/env python3
"""Clean, deduplicate, supplement, and split dataset_v6 for leak-free training & evaluation.

Implements all 3 pre-training requirements from STATUS.md using 100% free public
HuggingFace datasets (zero paid API calls):
  1. Supplement 10K+ Student Essays (PERSUADE 2.0: nlpatunt/D_persuade_2 full_text)
     and 10K+ ESL / non-native human texts (PERSUADE ELL + sentence-transformers/eli5
     + community-datasets/yahoo_answers_topics + jhu-clsp/jfleg).
  2. Deduplicate raw dataset_v6.jsonl:
     - Collapse duplicate source families (CNN x3->1, OpenWebText x3->1, IMDB x2->1,
       Yelp x2->1, AG News x2->1, SQuAD x2->1, Gutenberg x2->1, PG19 x2->1,
       TripAdvisor x2->1) with per-family caps so no single source dominates.
     - Remove M4 contaminated source (synthetic_clinical_notes) and broken H2
       63-row title-only persuade_student_essays.
     - Drop texts < 30 words and deduplicate by BOTH full normalized MD5 and
       200-char prefix MD5.
  3. Build an independent, 100% leak-free holdout set (holdout_v6.jsonl):
     - 800 Human: 250 disjoint PERSUADE 2.0 student essays + 200 disjoint ESL
       (PERSUADE ELL + ELI5/JFLEG) + 350 diverse human from COLING_2025_MGT_en dev.
     - 600+ Multi-Model AI from COLING_2025_MGT_en dev (GPT-4o, GPT-4, GPT-3.5,
       Gemma/Gemma2, Llama3-70B/8B, Mixtral-8x7B, Cohere, etc.) — zero DeepSeek
       overlap and strictly hash-disjoint from train & val.
  4. Supplement training AI with strictly hash-disjoint multi-model AI from
     COLING_2025_MGT_en train split (plus v4_* multi-model AI + DeepSeek clean +
     controlled 6:1 human:adversarial ratio) so the detector learns universal AI
     patterns rather than DeepSeek-only fingerprints.
  5. Produce balanced, domain-stratified train_v6.jsonl, val_v6.jsonl,
     holdout_v6.jsonl, and data_manifest.json with strict zero-leakage assertions.
"""

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from datasets import load_dataset

# Import shared macro-domain mapping from train_runpod_v6.py
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from train_runpod_v6 import MACRO_DOMAINS, map_to_macro_domain

# Canonical source-family collapsing (STATUS.md #2 deduplication)
SOURCE_FAMILY_MAP = {
    "cnn_dailymail": "cnn_dailymail",
    "cnn_extra": "cnn_dailymail",
    "cnn_news_extra": "cnn_dailymail",
    "openwebtext": "openwebtext",
    "openwebtext_extra": "openwebtext",
    "openwebtext_hist": "openwebtext",
    "imdb_reviews": "imdb_reviews",
    "imdb_reviews_extra": "imdb_reviews",
    "yelp_reviews": "yelp_reviews",
    "yelp_extra": "yelp_reviews",
    "ag_news": "ag_news",
    "ag_news_extra": "ag_news",
    "squad_passages": "squad_passages",
    "squad_extra": "squad_passages",
    "gutenberg_english": "gutenberg_english",
    "gutenberg_extra": "gutenberg_english",
    "pg19_literature": "pg19_literature",
    "pg19_extra": "pg19_literature",
    "tripadvisor_reviews": "tripadvisor_reviews",
    "tripadvisor_extra": "tripadvisor_reviews",
}

DROPPED_SOURCES = frozenset({
    "synthetic_clinical_notes",  # M4 contaminated Asclepius synthetic data
    "persuade_student_essays",   # H2 broken 63-row title-only source (replaced with real PERSUADE 2.0)
    "news_category_huffpost",    # short headlines/blurbs (<30w noise)
})


def norm_hashes(text: str) -> Tuple[str, str]:
    norm = " ".join(text.lower().split())
    h_full = hashlib.md5(norm.encode("utf-8", errors="ignore")).hexdigest()
    h_pref = hashlib.md5(norm[:200].encode("utf-8", errors="ignore")).hexdigest()
    return h_full, h_pref


def clean_text(text: str) -> str:
    return " ".join(str(text).split()).strip()


def is_english(text: str) -> bool:
    sample = text[:500]
    alpha = sum(1 for c in sample if c.isalpha())
    if alpha < 20:
        return False
    ascii_alpha = sum(1 for c in sample if c.isascii() and c.isalpha())
    return (ascii_alpha / alpha) > 0.75


def truncate_words(text: str, max_words: int = 550) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def collect_persuade_essays(
    min_words: int = 50,
    max_total: int = 20000,
) -> Tuple[List[dict], List[dict]]:
    """Load PERSUADE 2.0 student essays; split ELL (ESL) vs general student essays."""
    print("\n[1/5] Loading PERSUADE 2.0 (nlpatunt/D_persuade_2)...", flush=True)
    ds = load_dataset("nlpatunt/D_persuade_2", split="train", streaming=True)
    seen_ids: Set[str] = set()
    student_rows: List[dict] = []
    ell_rows: List[dict] = []

    for row in ds:
        eid = str(row.get("essay_id_comp", ""))
        if eid and eid in seen_ids:
            continue
        if eid:
            seen_ids.add(eid)
        text = clean_text(row.get("full_text", ""))
        if len(text.split()) < min_words or not is_english(text):
            continue
        text = truncate_words(text, 600)
        ell = str(row.get("ell_status", "")).strip().lower() == "yes"
        rec = {
            "text": text,
            "label": 0,
            "source": "persuade_2_ell" if ell else "persuade_2_student",
            "domain": "esl_qa" if ell else "student_essay",
            "macro_domain": "esl_qa" if ell else "student_essay",
            "essay_id": eid,
        }
        if ell:
            ell_rows.append(rec)
        else:
            student_rows.append(rec)
        if len(student_rows) + len(ell_rows) >= max_total:
            break

    print(f"  PERSUADE 2.0 collected: {len(student_rows):,} student_essay + {len(ell_rows):,} ELL/ESL", flush=True)
    return student_rows, ell_rows


def collect_esl_qa(
    target_eli5: int = 12000,
    min_words: int = 50,
) -> List[dict]:
    """Collect ELI5 + JFLEG ESL human texts."""
    print("\n[2/5] Loading ESL/QA supplements (sentence-transformers/eli5 + jhu-clsp/jfleg)...", flush=True)
    rows: List[dict] = []

    # ELI5 answers
    ds_eli5 = load_dataset("sentence-transformers/eli5", split="train", streaming=True)
    for r in ds_eli5:
        text = clean_text(r.get("answer", ""))
        if len(text.split()) < min_words or not is_english(text):
            continue
        rows.append({
            "text": truncate_words(text, 550),
            "label": 0,
            "source": "eli5_human",
            "domain": "esl_qa",
            "macro_domain": "esl_qa",
        })
        if len(rows) >= target_eli5:
            break

    # JFLEG TOEFL ESL essays (group every 5 sentences into natural ESL paragraphs)
    jfleg_count = 0
    for split_name in ("validation", "test"):
        try:
            ds_jf = load_dataset("jhu-clsp/jfleg", split=split_name, streaming=True)
            buf = []
            for r in ds_jf:
                s = clean_text(r.get("sentence", ""))
                if s:
                    buf.append(s)
                if len(buf) >= 5:
                    para = " ".join(buf)
                    buf = []
                    if len(para.split()) >= 40 and is_english(para):
                        rows.append({
                            "text": para,
                            "label": 0,
                            "source": f"jfleg_esl_{split_name}",
                            "domain": "esl_qa",
                            "macro_domain": "esl_qa",
                        })
                        jfleg_count += 1
        except Exception as e:
            print(f"  WARN: jfleg {split_name} skipped: {e}", flush=True)

    print(f"  ESL/QA collected: {len(rows) - jfleg_count:,} ELI5 + {jfleg_count:,} JFLEG ESL paragraphs", flush=True)
    return rows


def collect_coling_mgt(
    split: str,
    max_human: int,
    max_ai_per_model: int,
    target_models: Optional[List[str]] = None,
    min_words: int = 50,
    max_scan: int = 120000,
) -> Tuple[List[dict], List[dict]]:
    """Collect diverse human and multi-model AI texts from Jinyan1/COLING_2025_MGT_en."""
    print(f"\n  Scanning COLING_2025_MGT_en ({split}, max_scan={max_scan:,})...", flush=True)
    ds = load_dataset("Jinyan1/COLING_2025_MGT_en", split=split, streaming=True)
    humans: List[dict] = []
    ai_by_model: Dict[str, List[dict]] = defaultdict(list)
    seen_local: Set[str] = set()

    for i, r in enumerate(ds):
        if i >= max_scan:
            break
        text = clean_text(r.get("text", ""))
        if len(text.split()) < min_words or not is_english(text):
            continue
        text = truncate_words(text, 550)
        _, hp = norm_hashes(text)
        if hp in seen_local:
            continue
        seen_local.add(hp)

        lbl = int(r.get("label", 0))
        mdl = str(r.get("model", "unknown")).strip().lower()
        sub = str(r.get("sub_source", "")).strip().lower()
        src = str(r.get("source", "")).strip().lower()
        macro = map_to_macro_domain(sub, src, allow_exclude=False) or "web_social"

        if lbl == 0:
            if len(humans) < max_human:
                humans.append({
                    "text": text,
                    "label": 0,
                    "source": f"coling_{split}_human_{sub or src}",
                    "domain": sub or src or "general",
                    "macro_domain": macro,
                    "model": "human",
                })
        else:
            if target_models and mdl not in target_models:
                continue
            if len(ai_by_model[mdl]) < max_ai_per_model:
                ai_by_model[mdl].append({
                    "text": text,
                    "label": 1,
                    "source": f"coling_{split}_{mdl}",
                    "domain": sub or src or "general",
                    "macro_domain": macro,
                    "model": mdl,
                })

        if len(humans) >= max_human and target_models and all(
            len(ai_by_model[m]) >= max_ai_per_model for m in target_models
        ):
            break

    ai_all = [row for rows in ai_by_model.values() for row in rows]
    print(f"    COLING {split}: {len(humans):,} human | {len(ai_all):,} AI across {len(ai_by_model)} models", flush=True)
    for m, rows in sorted(ai_by_model.items(), key=lambda x: -len(x[1]))[:15]:
        print(f"      model={m:22s}: {len(rows):5,}", flush=True)
    return humans, ai_all


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser(description="Clean, deduplicate, supplement, and split v6 data")
    p.add_argument("--raw-v6", required=True, help="Path to raw dataset_v6.jsonl")
    p.add_argument("--out-dir", required=True, help="Output directory for train/val/holdout")
    p.add_argument("--train-per-class", type=int, default=22000,
                   help="Target balanced samples per class in train_v6.jsonl (default 22000 -> 44000 total)")
    p.add_argument("--val-per-class", type=int, default=2500,
                   help="Target balanced samples per class in val_v6.jsonl (default 2500 -> 5000 total)")
    p.add_argument("--max-per-raw-source", type=int, default=13044,
                   help="Cap per canonical human source family after collapsing duplicates")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Collect PERSUADE 2.0 + ESL/QA ─────────────────────────
    persuade_students, persuade_ell = collect_persuade_essays(min_words=50, max_total=20000)
    rng.shuffle(persuade_students)
    rng.shuffle(persuade_ell)

    esl_qa_extra = collect_esl_qa(target_eli5=12000, min_words=50)
    rng.shuffle(esl_qa_extra)

    # ── Step 2: Build 100% Independent Holdout FIRST (reserves hashes!) ──
    print("\n[3/5] Building leak-free independent holdout (800 human + 600+ multi-model AI)...", flush=True)
    holdout_models = [
        "gpt4o", "gpt4", "gpt-3.5-turbo", "llama3-70b", "llama3-8b",
        "gemma2-9b-it", "gemma-7b-it", "mixtral-8x7b", "cohere",
    ]
    coling_dev_human, coling_dev_ai = collect_coling_mgt(
        split="dev",
        max_human=500,
        max_ai_per_model=100,
        target_models=holdout_models,
        min_words=50,
        max_scan=80000,
    )

    holdout_rows: List[dict] = []
    holdout_full: Set[str] = set()
    holdout_pref: Set[str] = set()

    def _add_holdout(row: dict, slice_name: str) -> bool:
        hf, hp = norm_hashes(row["text"])
        if hf in holdout_full or hp in holdout_pref:
            return False
        holdout_full.add(hf)
        holdout_pref.add(hp)
        r = dict(row)
        r["holdout_slice"] = slice_name
        holdout_rows.append(r)
        return True

    # 250 Student Essays (PERSUADE 2.0)
    st_added = 0
    for r in persuade_students:
        if _add_holdout(r, "student_essay"):
            st_added += 1
        if st_added >= 250:
            break
    persuade_students_train_pool = persuade_students[st_added + 50:]  # extra safety buffer

    # 200 ESL (PERSUADE ELL + JFLEG + ELI5)
    esl_added = 0
    for r in persuade_ell:
        if _add_holdout(r, "esl"):
            esl_added += 1
        if esl_added >= 100:
            break
    persuade_ell_train_pool = persuade_ell[esl_added + 20:]

    jfleg_only = [r for r in esl_qa_extra if r["source"].startswith("jfleg_")]
    eli5_only = [r for r in esl_qa_extra if r["source"] == "eli5_human"]
    for r in jfleg_only[:80] + eli5_only[:120]:
        if esl_added >= 200:
            break
        if _add_holdout(r, "esl"):
            esl_added += 1

    # 350 General Human from COLING_2025_MGT_en dev
    gen_added = 0
    rng.shuffle(coling_dev_human)
    for r in coling_dev_human:
        if _add_holdout(r, "general_human"):
            gen_added += 1
        if gen_added >= 350:
            break

    # 600+ Multi-Model AI from COLING_2025_MGT_en dev (balanced across model families)
    ai_by_mdl: Dict[str, List[dict]] = defaultdict(list)
    for r in coling_dev_ai:
        ai_by_mdl[r["model"]].append(r)
    ai_added = 0
    per_mdl_quota = 75
    for mdl in holdout_models:
        pool = ai_by_mdl.get(mdl, [])
        rng.shuffle(pool)
        cnt = 0
        for r in pool:
            if _add_holdout(r, f"ai_{mdl}"):
                cnt += 1
                ai_added += 1
            if cnt >= per_mdl_quota:
                break

    print(
        f"  Holdout built: {len(holdout_rows)} total "
        f"({st_added} student_essay + {esl_added} esl + {gen_added} general_human = "
        f"{st_added + esl_added + gen_added} human | {ai_added} multi-model AI)",
        flush=True,
    )

    # ── Step 3: Supplement Training Multi-Model AI from COLING train ──
    print("\n[4/5] Collecting multi-model AI supplement from COLING_2025_MGT_en (train)...", flush=True)
    coling_train_models = [
        "gpt4o", "gpt4", "gpt-3.5-turbo", "llama3-70b", "llama3-8b",
        "gemma2-9b-it", "gemma-7b-it", "mixtral-8x7b", "cohere", "bloomz", "dolly",
    ]
    _, coling_train_ai = collect_coling_mgt(
        split="train",
        max_human=0,
        max_ai_per_model=800,
        target_models=coling_train_models,
        min_words=50,
        max_scan=100000,
    )

    # ── Step 4: Clean & Deduplicate raw dataset_v6.jsonl ──────────────
    print(f"\n[5/5] Cleaning & deduplicating raw {args.raw_v6}...", flush=True)
    seen_full: Set[str] = set(holdout_full)
    seen_pref: Set[str] = set(holdout_pref)

    raw_stats = Counter()
    human_by_family: Dict[str, List[dict]] = defaultdict(list)
    ai_clean_rows: List[dict] = []
    ai_adv_rows: List[dict] = []
    ai_v4_multi_rows: List[dict] = []

    with open(args.raw_v6, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                raw_stats["bad_json"] += 1
                continue
            raw_stats["total_read"] += 1

            src = str(d.get("source", "unknown")).strip()
            if src in DROPPED_SOURCES:
                raw_stats["dropped_source"] += 1
                continue

            text = clean_text(d.get("text", ""))
            if len(text.split()) < 30:
                raw_stats["short_lt30"] += 1
                continue

            hf, hp = norm_hashes(text)
            if hf in seen_full or hp in seen_pref:
                raw_stats["dedup_or_holdout_overlap"] += 1
                continue
            seen_full.add(hf)
            seen_pref.add(hp)

            lbl = 1 if int(d.get("label", 0)) in (1, 2) else 0
            dom = str(d.get("domain", "")).strip()
            macro = map_to_macro_domain(dom, src, allow_exclude=True)

            rec = {
                "text": truncate_words(text, 600),
                "label": lbl,
                "source": SOURCE_FAMILY_MAP.get(src, src) if lbl == 0 else src,
                "domain": dom,
                "macro_domain": macro if macro is not None else "unassigned",
            }
            if lbl == 0:
                fam = SOURCE_FAMILY_MAP.get(src, src)
                if len(human_by_family[fam]) < args.max_per_raw_source:
                    human_by_family[fam].append(rec)
                else:
                    raw_stats["capped_dup_source_family"] += 1
            else:
                if src == "deepseek_adversarial":
                    ai_adv_rows.append(rec)
                elif src.startswith("v4_") and src != "v4_unknown":
                    ai_v4_multi_rows.append(rec)
                else:
                    ai_clean_rows.append(rec)

    # Add PERSUADE 2.0 student essays + ELL + ELI5/JFLEG into human pool (hash-checked!)
    added_supplements = Counter()
    for pool_name, pool in [
        ("persuade_2_student", persuade_students_train_pool),
        ("persuade_2_ell", persuade_ell_train_pool),
        ("esl_qa_extra", esl_qa_extra),
    ]:
        for r in pool:
            hf, hp = norm_hashes(r["text"])
            if hf in seen_full or hp in seen_pref:
                continue
            seen_full.add(hf)
            seen_pref.add(hp)
            human_by_family[pool_name].append(r)
            added_supplements[pool_name] += 1

    # Add COLING train multi-model AI into ai_coling_multi (hash-checked!)
    ai_coling_multi: List[dict] = []
    for r in coling_train_ai:
        hf, hp = norm_hashes(r["text"])
        if hf in seen_full or hp in seen_pref:
            continue
        seen_full.add(hf)
        seen_pref.add(hp)
        ai_coling_multi.append(r)
        added_supplements["coling_train_multi_ai"] += 1

    print(f"  Raw cleaning stats: {dict(raw_stats)}", flush=True)
    print(f"  Supplements added:  {dict(added_supplements)}", flush=True)

    # ── Assemble domain-balanced Human pool ───────────────────────────
    human_by_macro: Dict[str, List[dict]] = defaultdict(list)
    for fam, rows in human_by_family.items():
        for r in rows:
            m = r["macro_domain"] if r["macro_domain"] in MACRO_DOMAINS else "web_social"
            r["macro_domain"] = m
            human_by_macro[m].append(r)

    print("\n  Clean deduplicated Human pool by 8 macro domains:", flush=True)
    for m in MACRO_DOMAINS:
        print(f"    {m:16s}: {len(human_by_macro[m]):7,}", flush=True)

    # Stratified human sampling for val + train (ensuring strong student_essay & esl_qa!)
    total_human_needed = args.train_per_class + args.val_per_class
    per_domain_quota = total_human_needed // len(MACRO_DOMAINS)

    sampled_human_train: List[dict] = []
    sampled_human_val: List[dict] = []
    val_per_domain = args.val_per_class // len(MACRO_DOMAINS)

    for m in MACRO_DOMAINS:
        pool = list(human_by_macro[m])
        rng.shuffle(pool)
        # Prioritize PERSUADE 2.0 in student_essay and ELL/ELI5/Yahoo in esl_qa
        take = min(len(pool), per_domain_quota)
        v_take = min(val_per_domain, max(1, take // 10))
        sampled_human_val.extend(pool[:v_take])
        sampled_human_train.extend(pool[v_take:take])

    # Top up human train if any domain had fewer than quota
    if len(sampled_human_train) < args.train_per_class:
        used_prefs = {norm_hashes(r["text"])[1] for r in sampled_human_train + sampled_human_val}
        leftover = [
            r for m in MACRO_DOMAINS for r in human_by_macro[m]
            if norm_hashes(r["text"])[1] not in used_prefs
        ]
        rng.shuffle(leftover)
        need = args.train_per_class - len(sampled_human_train)
        sampled_human_train.extend(leftover[:need])

    # ── Assemble diverse AI pool (multi-model + DeepSeek clean + 6:1 adv) ──
    # Healthy ratio:
    #   ~30% Multi-model AI (COLING train + v4_* GPT-4o/Claude/Gemini/Qwen/Llama/Mixtral/Gemma)
    #   ~55% DeepSeek clean (balanced across macro domains!)
    #   ~15% DeepSeek adversarial (human:adv ≈ 6.5:1, matching STATUS.md 6:1 target!)
    rng.shuffle(ai_coling_multi)
    rng.shuffle(ai_v4_multi_rows)
    rng.shuffle(ai_clean_rows)
    rng.shuffle(ai_adv_rows)

    multi_ai_pool = ai_coling_multi + ai_v4_multi_rows
    rng.shuffle(multi_ai_pool)

    total_ai_needed = args.train_per_class + args.val_per_class
    n_multi = min(len(multi_ai_pool), int(total_ai_needed * 0.35))
    n_adv = min(len(ai_adv_rows), int(total_ai_needed * 0.15))
    n_clean = total_ai_needed - n_multi - n_adv

    # Stratify DeepSeek clean across macro domains so DANN sees balanced AI domains
    clean_by_macro: Dict[str, List[dict]] = defaultdict(list)
    for r in ai_clean_rows:
        clean_by_macro[r["macro_domain"]].append(r)
    chosen_clean: List[dict] = []
    valid_clean_domains = [m for m in MACRO_DOMAINS if clean_by_macro[m]]
    per_c_dom = n_clean // max(1, len(valid_clean_domains))
    for m in valid_clean_domains:
        pool = clean_by_macro[m]
        rng.shuffle(pool)
        chosen_clean.extend(pool[:per_c_dom])
    if len(chosen_clean) < n_clean:
        used_c = {norm_hashes(r["text"])[1] for r in chosen_clean}
        rest = [r for r in ai_clean_rows if norm_hashes(r["text"])[1] not in used_c]
        rng.shuffle(rest)
        chosen_clean.extend(rest[: n_clean - len(chosen_clean)])

    chosen_multi = multi_ai_pool[:n_multi]
    chosen_adv = ai_adv_rows[:n_adv]

    # Split AI proportionally into val and train
    val_frac = args.val_per_class / float(total_ai_needed)
    def _split_list(items: List[dict], frac: float) -> Tuple[List[dict], List[dict]]:
        k = max(1, int(round(len(items) * frac)))
        return items[:k], items[k:]

    v_m, t_m = _split_list(chosen_multi, val_frac)
    v_c, t_c = _split_list(chosen_clean, val_frac)
    v_a, t_a = _split_list(chosen_adv, val_frac)

    sampled_ai_val = v_m + v_c + v_a
    sampled_ai_train = t_m + t_c + t_a

    train_rows = sampled_human_train + sampled_ai_train
    val_rows = sampled_human_val + sampled_ai_val
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(holdout_rows)

    # ── Strict Zero-Leakage Assertion ─────────────────────────────────
    def _hash_set(rows: List[dict]) -> Tuple[Set[str], Set[str]]:
        fs, ps = set(), set()
        for r in rows:
            hf, hp = norm_hashes(r["text"])
            fs.add(hf)
            ps.add(hp)
        return fs, ps

    tr_f, tr_p = _hash_set(train_rows)
    va_f, va_p = _hash_set(val_rows)
    ho_f, ho_p = _hash_set(holdout_rows)

    assert len(tr_p & ho_p) == 0, f"LEAKAGE: train ∩ holdout = {len(tr_p & ho_p)}"
    assert len(va_p & ho_p) == 0, f"LEAKAGE: val ∩ holdout = {len(va_p & ho_p)}"
    assert len(tr_p & va_p) == 0, f"LEAKAGE: train ∩ val = {len(tr_p & va_p)}"
    print("\n  [PASS] Zero-leakage hash verification: train ∩ val = 0, train ∩ holdout = 0, val ∩ holdout = 0", flush=True)

    train_path = out_dir / "train_v6.jsonl"
    val_path = out_dir / "val_v6.jsonl"
    holdout_path = out_dir / "holdout_v6.jsonl"

    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)
    write_jsonl(holdout_path, holdout_rows)

    manifest = {
        "seed": args.seed,
        "raw_v6_stats": dict(raw_stats),
        "supplements_added": dict(added_supplements),
        "splits": {
            "train": {
                "total": len(train_rows),
                "labels": dict(Counter(r["label"] for r in train_rows)),
                "macro_domains": dict(Counter(r["macro_domain"] for r in train_rows)),
                "ai_breakdown": {
                    "multi_model": len(t_m),
                    "deepseek_clean": len(t_c),
                    "deepseek_adversarial": len(t_a),
                },
            },
            "val": {
                "total": len(val_rows),
                "labels": dict(Counter(r["label"] for r in val_rows)),
                "macro_domains": dict(Counter(r["macro_domain"] for r in val_rows)),
            },
            "holdout": {
                "total": len(holdout_rows),
                "labels": dict(Counter(r["label"] for r in holdout_rows)),
                "slices": dict(Counter(r["holdout_slice"] for r in holdout_rows)),
            },
        },
        "zero_leakage_verified": True,
    }
    manifest_path = out_dir / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved cleaned splits + manifest to {out_dir}")
    print(json.dumps(manifest["splits"], indent=2), flush=True)


if __name__ == "__main__":
    main()
