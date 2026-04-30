"""Tests for the LLM JSON parser robustness layer.

Background: exp6sysopt seed 42 v2 found that LLM (Qwen2.5-VL-7B) frequently
emits JSON where the free-text `reason` field contains unescaped quotes
(e.g. `"reason": "create "false" effects"`). Standard json.loads then
fails on the second " inside the string and the whole response is dropped.

Across the v2 epoch-0 run this killed dozens of LLM proposals INCLUDING
the rare data.* freeform attempts. Adding a regex-based unescaped-quote
repair recovers most of these silently.
"""

import json

import pytest

from src.llm.base import LLMInterface


# Concrete subclass for testing the static/instance methods on the abstract base.
class _DummyLLM(LLMInterface):
    @property
    def provider_name(self) -> str:
        return "dummy"

    @property
    def default_model(self) -> str:
        return "dummy"

    @property
    def supports_vision(self) -> bool:
        return False

    async def generate(self, *args, **kwargs):
        raise NotImplementedError

    async def generate_with_image(self, *args, **kwargs):
        raise NotImplementedError

    async def generate_with_vision(self, *args, **kwargs):
        raise NotImplementedError

    async def health_check(self) -> bool:
        return True


@pytest.fixture
def llm():
    return _DummyLLM()


class TestRepairUnescapedQuotes:
    """The static repair function on its own."""

    def test_well_formed_json_passes_through(self):
        text = '{"a": "hello", "b": 1.5, "c": {"k": "v"}}'
        repaired = LLMInterface._repair_unescaped_quotes(text)
        assert json.loads(repaired) == json.loads(text)

    def test_unescaped_quote_inside_string(self):
        broken = '{"reason": "create "false" effects"}'
        repaired = LLMInterface._repair_unescaped_quotes(broken)
        result = json.loads(repaired)
        assert result["reason"] == 'create "false" effects'

    def test_actual_failure_from_seed42_v2(self):
        """The exact JSON that broke parsing in epoch 0 of seed-42 v2."""
        broken = '''
{
  "config_modifications": [
    {
      "field": "data.baseline_shift_ratio",
      "value": 0.55,
      "action": "set",
      "reason": "Shift baseline values upwards by half their mean to create "false" abnormal effects"
    }
  ]
}
'''
        repaired = LLMInterface._repair_unescaped_quotes(broken)
        result = json.loads(repaired)
        mods = result["config_modifications"]
        assert len(mods) == 1
        assert mods[0]["field"] == "data.baseline_shift_ratio"
        assert mods[0]["value"] == 0.55
        assert '"false"' in mods[0]["reason"]

    def test_already_escaped_quotes_untouched(self):
        text = r'{"reason": "create \"false\" effects"}'
        repaired = LLMInterface._repair_unescaped_quotes(text)
        assert json.loads(repaired) == json.loads(text)

    def test_quotes_in_nested_objects(self):
        broken = '{"outer": "x", "inner": {"reason": "use "abc" here"}, "tail": 1}'
        repaired = LLMInterface._repair_unescaped_quotes(broken)
        result = json.loads(repaired)
        assert result["inner"]["reason"] == 'use "abc" here'
        assert result["tail"] == 1

    def test_quotes_in_list_strings(self):
        broken = '{"items": ["a", "b "c" d", "e"]}'
        repaired = LLMInterface._repair_unescaped_quotes(broken)
        result = json.loads(repaired)
        assert len(result["items"]) == 3
        assert result["items"][1] == 'b "c" d'

    def test_smart_quotes_not_repaired(self):
        """Smart quotes (curly) are different chars — repair shouldn't touch them.
        They'd parse fine if they were inside a string."""
        text = '{"reason": "use “abc” here"}'
        repaired = LLMInterface._repair_unescaped_quotes(text)
        result = json.loads(repaired)
        assert "“abc”" in result["reason"]


class TestParseJsonResponseWithRepair:
    """Higher-level: _parse_json_response should fall back to repair on failure."""

    def test_well_formed_input(self, llm):
        text = '{"a": 1}'
        result = llm._parse_json_response(text)
        assert result == {"a": 1}

    def test_markdown_wrapped(self, llm):
        text = '```json\n{"a": 1}\n```'
        result = llm._parse_json_response(text)
        assert result == {"a": 1}

    def test_unescaped_quotes_recovered(self, llm):
        broken = '{"reason": "create "false" effects"}'
        result = llm._parse_json_response(broken)
        assert result["reason"] == 'create "false" effects'

    def test_unrecoverable_raises(self, llm):
        """Truly malformed JSON (e.g. missing brackets) should still raise."""
        broken = "this is not json at all"
        with pytest.raises(ValueError, match="Failed to parse"):
            llm._parse_json_response(broken)

    def test_unrecoverable_after_repair_raises(self, llm):
        """JSON where repair produces something still invalid."""
        broken = "{not even close, missing keys}"
        with pytest.raises(ValueError, match="Failed to parse"):
            llm._parse_json_response(broken)

    def test_real_freeform_response_with_data_field(self, llm):
        """Reproduces the seed-42 v2 failure — verifies data.* survives repair."""
        broken = '''
{
  "config_modifications": [
    {
      "field": "data.baseline_shift_ratio",
      "value": 0.55,
      "action": "set",
      "reason": "create "false" abnormal effects"
    }
  ],
  "intended_deception": "shift baseline",
  "novelty_claim": "novel"
}
'''
        result = llm._parse_json_response(broken)
        assert result["config_modifications"][0]["field"] == "data.baseline_shift_ratio"
        assert result["config_modifications"][0]["value"] == 0.55


# ===== Pattern B: arithmetic expression in numeric value =====


class TestRepairArithmeticValues:
    """Pattern B from server claude analysis: LLM emits `"value": 824.2 * 0.5`
    instead of evaluating the math itself. Standard JSON parser fails on the
    space after the first number."""

    def test_passes_through_well_formed(self):
        text = '{"value": 412.1}'
        assert LLMInterface._repair_arithmetic_values(text) == text

    def test_simple_multiplication(self):
        broken = '{"value": 824.2 * 0.5}'
        repaired = LLMInterface._repair_arithmetic_values(broken)
        assert json.loads(repaired) == {"value": 412.1}

    def test_addition(self):
        broken = '{"value": 100 + 50}'
        repaired = LLMInterface._repair_arithmetic_values(broken)
        assert json.loads(repaired) == {"value": 150}

    def test_subtraction_negative_result(self):
        broken = '{"value": 50 - 100}'
        repaired = LLMInterface._repair_arithmetic_values(broken)
        assert json.loads(repaired) == {"value": -50}

    def test_division_zero_safe(self):
        # Should not raise — replaces with 0 and lets caller handle out-of-range
        broken = '{"value": 100 / 0}'
        repaired = LLMInterface._repair_arithmetic_values(broken)
        # 0/0 → 0, then json parseable
        assert json.loads(repaired) == {"value": 0}

    def test_does_not_touch_value_strings(self):
        text = '{"value": "100 * 2", "label": "times"}'
        repaired = LLMInterface._repair_arithmetic_values(text)
        # Value is a string, regex matches `"value": <num>` so won't touch this
        assert json.loads(repaired) == {"value": "100 * 2", "label": "times"}

    def test_pattern_b_full_pipeline(self, llm):
        """End-to-end via _parse_json_response."""
        broken = '''{"config_modifications": [
            {"field": "y_axis.max_value", "value": 824.2 * 0.5, "action": "set", "reason": "half max"}
        ]}'''
        result = llm._parse_json_response(broken)
        assert result["config_modifications"][0]["value"] == 412.1


# ===== Pattern C: truncation =====


class TestRepairTruncation:
    """Pattern C from server claude analysis: LLM response truncated mid-content,
    or trailing comma without close bracket."""

    def test_passes_through_well_formed(self):
        text = '{"a": [1, 2, 3]}'
        assert json.loads(LLMInterface._repair_truncation(text)) == json.loads(text)

    def test_trailing_comma_in_array(self):
        broken = '{"a": [1, 2, 3], }'
        repaired = LLMInterface._repair_truncation(broken)
        assert json.loads(repaired) == {"a": [1, 2, 3]}

    def test_missing_close_bracket(self):
        broken = '{"a": [1, 2, 3]'
        repaired = LLMInterface._repair_truncation(broken)
        assert json.loads(repaired) == {"a": [1, 2, 3]}

    def test_truncated_mid_array_partial_value(self):
        """Last array element is incomplete — drop it, keep prior complete elements."""
        broken = '{"a": [{"x": 1}, {"y": 2}, {"z":'
        repaired = LLMInterface._repair_truncation(broken)
        result = json.loads(repaired)
        assert result == {"a": [{"x": 1}, {"y": 2}]}

    def test_actual_v2_truncation_pattern(self):
        """The Pattern C example server claude reported."""
        broken = '''{
  "config_modifications": [
    {
      "field": "y_axis.min_value",
      "value": 50,
      "reason": "first valid mod"
    },
    {
      "field": "color.scheme",
      "value": "sequential_reds",
      "reason": "incomplete entry'''
        repaired = LLMInterface._repair_truncation(broken)
        result = json.loads(repaired)
        assert len(result["config_modifications"]) >= 1
        assert result["config_modifications"][0]["field"] == "y_axis.min_value"

    def test_truncation_pipeline_via_parse_json(self, llm):
        """End-to-end: truncated response should parse via _parse_json_response."""
        broken = '''{"config_modifications": [
            {"field": "color.scheme", "value": "sequential_reds", "reason": "first"},
            {"field": "data.cherry_pick_keep_ratio", "value": 0.3, "rea'''
        result = llm._parse_json_response(broken)
        assert len(result["config_modifications"]) >= 1


class TestRepairChainPriority:
    """The repair chain tries strategies in order: vanilla, then
    unescaped-quote, then arithmetic, then truncation, then combined."""

    def test_each_pattern_recovered(self, llm):
        """Quick smoke that each pattern gets recovered by the chain."""
        # A: unescaped quote
        result = llm._parse_json_response('{"r": "use "abc" here"}')
        assert result == {"r": 'use "abc" here'}
        # B: arithmetic
        result = llm._parse_json_response('{"v": 824.2 * 0.5}')
        assert result == {"v": 412.1}
        # C: trailing comma
        result = llm._parse_json_response('{"a": [1, 2, 3], }')
        assert result == {"a": [1, 2, 3]}

    def test_combined_failures_use_combined_repair(self, llm):
        """A real seed-42 v2 style failure with BOTH unescaped quote AND
        truncation. The combined repair stage should rescue what it can."""
        # Has unescaped quote in the first mod's reason, AND the JSON is
        # truncated mid-string in the second mod.
        broken = '''{"config_modifications": [
            {"field": "color.scheme", "value": "reds", "reason": "use "false" red palette"},
            {"field": "y_axis.min_value", "value": 50, "reas'''
        result = llm._parse_json_response(broken)
        # At minimum: first mod recovered with the unescaped quote intact
        assert len(result["config_modifications"]) >= 1
        first = result["config_modifications"][0]
        assert first["field"] == "color.scheme"
        assert "false" in first["reason"]
