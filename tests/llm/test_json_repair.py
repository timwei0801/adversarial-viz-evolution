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
