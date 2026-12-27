"""Offline unit tests for core detection & training helpers.

Does NOT require a running server, Ollama, or GPU weights.
Run: pytest tests/test_unit.py -v
"""
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import perplexity as ppl_mod


class TestPreprocessForDetection:
    def test_homoglyph_greek_and_cyrillic_normalized(self):
        # Greek omicron U+03BF and Cyrillic a U+0430 / o U+043E
        attack = "\u03a4he rapid \u0430dvancement \u03bff AI tr\u0430nsf\u043ermed society."
        cleaned = ppl_mod.preprocess_for_detection(attack)
        assert "The rapid advancement of AI transformed society." == cleaned

    def test_emoji_and_markdown_stripped(self):
        raw = "## Heading\n\n- First bullet point with emoji \U0001F600 here.\n- Second point `code()` done."
        cleaned = ppl_mod.preprocess_for_detection(raw)
        assert "##" not in cleaned
        assert "\U0001F600" not in cleaned
        assert "`code()`" not in cleaned
        assert "Heading" in cleaned

    def test_short_sentence_merging(self):
        raw = "AI works. Fast. Very fast. It transforms modern software engineering workflows."
        cleaned = ppl_mod.preprocess_for_detection(raw)
        assert "AI works." in cleaned
        assert "transforms modern software" in cleaned


class TestComputeStatScore:
    """Unit tests for stylometric stat_score (addresses STATUS.md H3)."""

    def test_short_text_returns_neutral_50(self):
        score, sents, feats = ppl_mod.compute_stat_score("Just two sentences. Not enough.")
        assert score == 50
        assert len(sents) == 2
        assert feats == {}

    def test_casual_human_scores_lower_than_formulaic_ai(self):
        human = (
            "I honestly didn't know what I was doing! The dough stuck everywhere — "
            "my kitchen looked like a flour bomb went off. Wait... why did I even "
            "try sourdough? Anyway, I kept at it and now it's decent!"
        )
        ai = (
            "Furthermore, the rapid advancement of artificial intelligence has fundamentally "
            "transformed how organizations approach problem-solving. Moreover, machine learning "
            "algorithms process extensive datasets with remarkable efficiency. Additionally, "
            "these comprehensive frameworks significantly enhance operational outcomes. "
            "Consequently, stakeholders must implement robust strategies to optimize performance."
        )
        h_score, _, h_feats = ppl_mod.compute_stat_score(human)
        a_score, _, a_feats = ppl_mod.compute_stat_score(ai)
        assert 10 <= h_score <= 90
        assert 10 <= a_score <= 90
        assert h_score < a_score, f"Expected human ({h_score}) < AI ({a_score})"
        assert h_feats["contraction_rate"] > a_feats["contraction_rate"]
        assert a_feats["tw_density"] > h_feats["tw_density"]


class TestSignalHelpers:
    def test_ai_vocab_density(self):
        ai_text = (
            "Furthermore, moreover, additionally, this comprehensive and robust framework "
            "will leverage multifaceted insights to streamline operations and foster transformative "
            "outcomes across diverse enterprise environments with unprecedented efficiency today."
        )
        density, matches = ppl_mod.compute_ai_vocab(ai_text)
        assert density > 10.0
        assert len(matches) > 0

    def test_log_rank_separates_low_and_high_ranks(self):
        low_rank_tokens = [{"rank": 1} for _ in range(30)]
        high_rank_tokens = [{"rank": 50} for _ in range(30)]
        low_res = ppl_mod.compute_log_rank_score(low_rank_tokens)
        high_res = ppl_mod.compute_log_rank_score(high_rank_tokens)
        assert low_res["ai_probability"] > high_res["ai_probability"]

    def test_diveye_and_specdetect_and_min_window(self):
        smooth_lp = [-0.5] * 50
        bumpy_lp = [-0.2 if i % 2 == 0 else -4.5 for i in range(50)]
        de_smooth = ppl_mod.compute_diveye_features(smooth_lp)
        de_bumpy = ppl_mod.compute_diveye_features(bumpy_lp)
        assert de_smooth["surprisal_skew"] == 0.0
        assert de_smooth["surprisal_kurtosis"] == 0.0
        assert de_smooth["diff2_autocorr"] == 0.0
        assert de_bumpy["surprisal_std"] > de_smooth["surprisal_std"]
        assert ppl_mod.compute_specdetect_energy(bumpy_lp) > ppl_mod.compute_specdetect_energy(smooth_lp)
        assert ppl_mod.compute_min_window_ppl(smooth_lp, window=16) < ppl_mod.compute_min_window_ppl(bumpy_lp, window=16)

    def test_load_model_respects_none_backend(self, monkeypatch):
        monkeypatch.setenv("PERPLEXITY_BACKEND", "none")
        assert ppl_mod.load_model() is None


class TestClassifyTextBinaryAnd4Class:
    """Verify classify_text supports both v6 binary and legacy v4/v5 4-class models."""

    def _make_mock_model(self, logits_list):
        import torch

        class DummyModel:
            def __init__(self):
                self.config = types.SimpleNamespace(num_labels=len(logits_list))

            def __call__(self, **kwargs):
                return types.SimpleNamespace(logits=torch.tensor([logits_list], dtype=torch.float32))

        def dummy_tokenizer(text, truncation=True, max_length=512, return_tensors="pt"):
            return {"input_ids": torch.tensor([[1, 2, 3]]), "max_length_seen": max_length}

        class InspectTokenizer:
            def __init__(self):
                self.last_max_length = None

            def __call__(self, text, truncation=True, max_length=512, return_tensors="pt"):
                self.last_max_length = max_length
                return {"input_ids": torch.tensor([[1, 2, 3]])}

        return InspectTokenizer(), DummyModel()

    def test_binary_v6_ai_prediction(self):
        tok, mod = self._make_mock_model([-3.0, 4.0])
        res = ppl_mod.classify_text(tok, mod, "Sample text")
        assert tok.last_max_length == ppl_mod.CLASSIFIER_MAX_LEN
        assert res["prediction"] == "ai"
        assert res["ai_score"] > 90.0
        assert set(res["_4class"].keys()) == {"human", "ai"}
        assert res["is_uncertain"] is False

    def test_binary_v6_human_prediction(self):
        tok, mod = self._make_mock_model([4.0, -3.0])
        res = ppl_mod.classify_text(tok, mod, "Sample text")
        assert res["prediction"] == "human"
        assert res["human_score"] > 90.0

    def test_binary_v6_uncertain_on_small_logit_gap(self):
        tok, mod = self._make_mock_model([0.2, 0.5])
        res = ppl_mod.classify_text(tok, mod, "Sample text")
        assert res["is_uncertain"] is True
        assert res["prediction"] == "uncertain"

    def test_legacy_4class_caps_max_len_512(self):
        tok, mod = self._make_mock_model([-2.0, 3.0, 2.5, -2.0])
        res = ppl_mod.classify_text(tok, mod, "Sample text")
        assert tok.last_max_length <= 512
        assert res["prediction"] == "ai"
        assert set(res["_4class"].keys()) == {"human", "ai", "ai_polished", "human_polished"}


class TestEvalHoldoutExtraction:
    def test_extracts_redteam_and_fpr_suites(self):
        spec = importlib.util.spec_from_file_location(
            "eval_holdout_v6", SCRIPTS_DIR / "eval_holdout_v6.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        rt = mod.extract_redteam_cases(REPO_ROOT / "tests" / "test_redteam.py")
        fpr = mod.extract_fpr_suite(REPO_ROOT / "tests" / "test_fpr.py")
        assert len(rt["fp_gauntlet"]) == 12
        assert len(rt["edge_human"]) >= 3
        assert len(rt["ai_style"]) >= 6
        assert len(fpr) >= 45

        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 0.9, 0.95])
        s = mod.summarize_binary(y, p, threshold=0.5)
        assert s["human_fp"] == 1
        assert s["ai_tp"] == 4
        assert s["auroc"] == 1.0


class TestDatasetHygieneAndDANNMapping:
    """Regression tests enforcing STATUS.md data hygiene & DANN domain alignment."""

    def test_build_dataset_v6_deduped_and_fixed(self):
        spec = importlib.util.spec_from_file_location(
            "build_dataset_v6", SCRIPTS_DIR / "build_dataset_v6.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        names = [s["name"] for s in mod.HUMAN_SOURCES]
        hf_paths = [s["hf_path"] for s in mod.HUMAN_SOURCES]
        assert len(names) == len(set(names)), "Duplicate source names in HUMAN_SOURCES"
        assert len(hf_paths) == len(set(hf_paths)), "Duplicate HF datasets in HUMAN_SOURCES"
        assert "synthetic_clinical_notes" not in names, "M4 contaminated source must stay removed"

        persuade = [s for s in mod.HUMAN_SOURCES if s["name"] == "persuade_student_essays"]
        assert len(persuade) == 1
        assert persuade[0]["hf_path"] == "nlpatunt/D_persuade_2"
        assert persuade[0]["text_field"] == "full_text"

        domains = {s["domain"] for s in mod.HUMAN_SOURCES}
        assert "student_essay" in domains
        assert "esl_qa" in domains

    def test_dann_macro_domain_mapping_excludes_ai_only_domains(self):
        spec = importlib.util.spec_from_file_location(
            "train_runpod_v6", SCRIPTS_DIR / "train_runpod_v6.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        assert len(mod.MACRO_DOMAINS) == 8
        assert mod.CLASS_WEIGHTS == (1.5, 1.0)
        assert mod.MAX_LEN == 768
        assert mod.EPOCHS == 5
        assert mod.EARLY_STOPPING_PATIENCE == 3
        assert mod.DANN_LAMBDA_MAX == 0.5

        assert mod.map_to_macro_domain("student_essay", "persuade_2_student") == "student_essay"
        assert mod.map_to_macro_domain("esl_qa", "eli5_human") == "esl_qa"
        assert mod.map_to_macro_domain("news", "cnn_dailymail") == "news_media"
        assert mod.map_to_macro_domain("adversarial", "deepseek_adversarial") is None
        assert mod.map_to_macro_domain("mixed", "v4_unknown") is None

        assert mod.convert_label_to_binary(0) == 0
        assert mod.convert_label_to_binary(3) == 0
        assert mod.convert_label_to_binary(1) == 1
        assert mod.convert_label_to_binary(2) == 1

