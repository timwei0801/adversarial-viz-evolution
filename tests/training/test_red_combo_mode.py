"""GATE (Step D CPU smoke) — Red combo-mode worker plumbing.

Hermetic: tiny in-memory tables, real matplotlib (Agg), a MOCK head critic
(plain dict). No torch / no vLLM / no GPU / no data pool. Exercises the full
combo episode: parse -> RedComboPipeline -> render -> label-aware reward.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import src.training.lora_subprocess_worker_grpo_red as w  # noqa: E402
from src.agents.red_agent.combo_pipeline import USABLE_COMBO_TYPES  # noqa: E402
from src.data.baseline_chart import build_baseline_chart  # noqa: E402
from src.training.trainer import _serialise_sample_data  # noqa: E402


def _bar_df():
    return pd.DataFrame(
        {"category": list("ABCDEFGH"), "value": [52.0, 58, 55, 61, 49, 64, 57, 60]}
    )


def _meta(df, chart_type, usable, oracle=True):
    base = build_baseline_chart(df, chart_type)
    return {
        "baseline_config_dict": base.to_dict(),
        "sample_data_records": _serialise_sample_data(df),
        "usable_manipulators": usable,
        "n_data_points": len(df),
        "data_stats": {},
        "red_action_space": "combo",
        "red_vuln_oracle_enabled": oracle,
        "red_learnability_detection_threshold": 0.4,
    }


def _mock_blue(labels, true_low=True):
    """Mock head /critique: low score on true labels (Blue misses) if true_low."""
    ts = {t: 0.2 for t in USABLE_COMBO_TYPES}
    for t in labels:
        ts[t] = 0.15 if true_low else 0.9
    return {"confidence": max(ts.values()), "type_scores": ts, "fallback": False}


# --------------------------------------------------------------------------- #
# vocabulary / prompt parity
# --------------------------------------------------------------------------- #


def test_usable_combo_types_parity():
    assert set(w._USABLE_COMBO_TYPES) == set(USABLE_COMBO_TYPES)
    assert len(w._USABLE_COMBO_TYPES) == 20


def test_combo_system_prompt_lists_all_types():
    for t in USABLE_COMBO_TYPES:
        assert t in w.COMBO_SYSTEM_PROMPT


def test_worker_imports_without_torch():
    # Must check in a CLEAN process — in the shared pytest run other tests
    # (e.g. test_classifier_head) load torch, polluting sys.modules.
    import subprocess
    import sys

    code = (
        "import sys; import src.training.lora_subprocess_worker_grpo_red; "
        "assert 'torch' not in sys.modules, 'worker pulled torch at import'; "
        "print('OK')"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=os.getcwd(),
    )
    assert (
        r.returncode == 0
    ), f"worker import is not torch-free:\n{r.stdout}\n{r.stderr}"


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #


def test_parse_combo_valid_and_clamps_severity():
    specs = w._parse_combo_completion(
        '{"attacks":[{"misleader_type":"truncated_axis","severity":1.7},'
        '{"misleader_type":"framing_bias","severity":-0.2}]}'
    )
    assert [s.misleader_type.value for s in specs] == ["truncated_axis", "framing_bias"]
    assert specs[0].severity == 1.0 and specs[1].severity == 0.0


def test_parse_combo_drops_unknown_type():
    specs = w._parse_combo_completion(
        '{"attacks":[{"misleader_type":"truncated_axis","severity":0.5},'
        '{"misleader_type":"color_manipulation","severity":0.5},'  # usable since vocab20
        '{"misleader_type":"NONSENSE","severity":0.5}]}'
    )
    assert [s.misleader_type.value for s in specs] == [
        "truncated_axis",
        "color_manipulation",
    ]


def test_parse_combo_empty_and_malformed():
    assert w._parse_combo_completion('{"attacks":[]}') == []
    assert w._parse_combo_completion("not json") == []
    assert w._parse_combo_completion('{"foo":1}') == []


def test_parse_combo_fence_wrapped():
    specs = w._parse_combo_completion(
        '```json\n{"attacks":[{"misleader_type":"cherry_picking","severity":0.8}]}\n```'
    )
    assert [s.misleader_type.value for s in specs] == ["cherry_picking"]


# --------------------------------------------------------------------------- #
# chat-message branch
# --------------------------------------------------------------------------- #


def test_build_chat_messages_combo_vs_freeform():
    md = _meta(_bar_df(), "bar", ["truncated_axis", "framing_bias"])
    msgs = w.build_chat_messages_for_grpo(md)
    assert msgs[0]["content"] == w.COMBO_SYSTEM_PROMPT
    assert "Applicable Techniques" in msgs[1]["content"]
    md2 = dict(md)
    md2["red_action_space"] = "freeform"
    assert w.build_chat_messages_for_grpo(md2)[0]["content"] == w.SFT_SYSTEM_PROMPT


# --------------------------------------------------------------------------- #
# render + guaranteed-correct labels + gate
# --------------------------------------------------------------------------- #


def test_combo_render_and_label_guaranteed_correct(tmp_path):
    df = _bar_df()
    md = _meta(df, "bar", ["truncated_axis", "framing_bias"])
    specs = w._parse_combo_completion(
        '{"attacks":[{"misleader_type":"truncated_axis","severity":0.8},'
        '{"misleader_type":"framing_bias","severity":0.6}]}'
    )
    cr, png = w._combo_render_and_label(specs, md, tmp_path, "c0")
    assert set(cr.labels) <= {"truncated_axis", "framing_bias"}
    assert len(cr.applied) >= 1
    assert png is not None and os.path.exists(png)


def test_combo_gate_blocks_inapplicable_on_pie(tmp_path):
    df = _bar_df()
    md = _meta(df, "pie", ["chart_type_mismatch", "framing_bias"])
    specs = w._parse_combo_completion(
        '{"attacks":[{"misleader_type":"truncated_axis","severity":0.9}]}'
    )
    cr, _png = w._combo_render_and_label(specs, md, tmp_path, "cpie")
    assert cr.labels == []
    assert cr.skipped and cr.skipped[0].reason == "not_applicable"


# --------------------------------------------------------------------------- #
# reward
# --------------------------------------------------------------------------- #


def test_combo_reward_label_aware_learnability(tmp_path):
    df = _bar_df()
    md = _meta(df, "bar", ["truncated_axis"])
    specs = w._parse_combo_completion(
        '{"attacks":[{"misleader_type":"truncated_axis","severity":0.8}]}'
    )
    cr, png = w._combo_render_and_label(specs, md, tmp_path, "c1")
    # Blue MISSES the true type (score 0.15 < threshold 0.4) -> full learnability
    r, dims = w._compute_combo_red_reward_with_breakdown(
        cr,
        md,
        0,
        1,
        real_blue_result=_mock_blue(cr.labels, true_low=True),
        rendered_png=png,
    )
    assert dims["r_learnability"] == pytest.approx(1.0)
    # Blue CATCHES it (score 0.9) -> learnability collapses toward 0
    r2, dims2 = w._compute_combo_red_reward_with_breakdown(
        cr,
        md,
        0,
        1,
        real_blue_result=_mock_blue(cr.labels, true_low=False),
        rendered_png=png,
    )
    assert dims2["r_learnability"] < 0.3
    assert r > r2


def test_combo_reward_falls_back_to_confidence_without_type_scores(tmp_path):
    df = _bar_df()
    md = _meta(df, "bar", ["truncated_axis"])
    specs = w._parse_combo_completion(
        '{"attacks":[{"misleader_type":"truncated_axis","severity":0.8}]}'
    )
    cr, png = w._combo_render_and_label(specs, md, tmp_path, "c2")
    # only 'confidence' present (e.g. fallback critic) -> reward still computes
    r, dims = w._compute_combo_red_reward_with_breakdown(
        cr,
        md,
        0,
        1,
        real_blue_result={"confidence": 0.2, "fallback": True},
        rendered_png=png,
    )
    assert 0.0 <= r <= 1.0
    assert dims["blue_conf"] == pytest.approx(0.2)


def test_combo_reward_uses_oracle_severity(tmp_path):
    df = pd.DataFrame({"category": list("ABCDE"), "value": [96.0, 97, 98, 99, 100]})
    md = _meta(df, "bar", ["truncated_axis"], oracle=True)
    specs = w._parse_combo_completion(
        '{"attacks":[{"misleader_type":"truncated_axis","severity":0.9}]}'
    )
    cr, png = w._combo_render_and_label(specs, md, tmp_path, "c3")
    r, dims = w._compute_combo_red_reward_with_breakdown(
        cr, md, 0, 1, real_blue_result=_mock_blue(cr.labels), rendered_png=png
    )
    assert cr.oracle is not None
    assert dims["r_severity"] == pytest.approx(float(cr.oracle["severity"]), abs=1e-6)
    assert dims["r_vuln"] == pytest.approx(float(cr.oracle["severity"]), abs=1e-6)


def test_combo_reward_empty_is_degenerate(tmp_path):
    df = _bar_df()
    md = _meta(df, "bar", ["truncated_axis"])
    cr, png = w._combo_render_and_label([], md, tmp_path, "c4")
    r, dims = w._compute_combo_red_reward_with_breakdown(
        cr, md, 0, 1, real_blue_result=_mock_blue([]), rendered_png=png
    )
    assert dims["r_validity"] == 0.0
    assert dims["r_learnability"] == 0.0
    assert r == pytest.approx(0.0)


def test_combo_rewards_distinct_across_cases(tmp_path):
    """Four canned cases must yield non-identical rewards (GRPO advantage > 0)."""
    df = _bar_df()
    md = _meta(df, "bar", ["truncated_axis", "framing_bias", "cherry_picking"])
    cases = [
        '{"attacks":[{"misleader_type":"truncated_axis","severity":0.8},{"misleader_type":"framing_bias","severity":0.6}]}',
        '{"attacks":[{"misleader_type":"framing_bias","severity":0.4}]}',
        '{"attacks":[]}',
        "garbage",
    ]
    rewards = []
    for i, text in enumerate(cases):
        specs = w._parse_combo_completion(text)
        cr, png = w._combo_render_and_label(specs, md, tmp_path, f"d{i}")
        r, _ = w._compute_combo_red_reward_with_breakdown(
            cr,
            md,
            0,
            1,
            real_blue_result=_mock_blue(cr.labels if cr else []),
            rendered_png=png,
            mod_count_weight=0.15,
        )
        rewards.append(r)
    assert len(set(round(x, 4) for x in rewards)) >= 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
