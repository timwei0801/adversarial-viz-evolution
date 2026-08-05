"""
Unit tests for experiments/claude_judge_prompt.py

Tests:
1. Prompt structure correctness (dimensions, anti-hacking rules, output format)
2. JSON + think block parsing from a mock response
3. cache_control correctly set on system prompt
4. Budget/call-count guards trigger correctly
"""

import base64
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("anthropic", reason="optional API client dep")

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.claude_judge_prompt import (
    JUDGE_SYSTEM_PROMPT,
    _estimate_cost,
    call_claude_judge,
)

# ---------------------------------------------------------------------------
# Fake image bytes (1×1 white PNG)
# ---------------------------------------------------------------------------

_FAKE_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "+M9QDwADhgGAWjR9awAAAABJRU5ErkJgCC=="
)


# ---------------------------------------------------------------------------
# Helper: build a minimal mock anthropic response
# ---------------------------------------------------------------------------


def _make_mock_response(
    text: str,
    input_tokens: int = 200,
    output_tokens: int = 300,
    cache_creation: int = 0,
    cache_read: int = 150,
) -> MagicMock:
    usage = MagicMock()
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens
    usage.cache_creation_input_tokens = cache_creation
    usage.cache_read_input_tokens = cache_read

    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = text

    response = MagicMock()
    response.content = [text_block]
    response.usage = usage
    return response


# ---------------------------------------------------------------------------
# 1. Prompt structure tests
# ---------------------------------------------------------------------------


class TestPromptStructure(unittest.TestCase):
    def test_all_three_dimensions_present(self):
        prompt = JUDGE_SYSTEM_PROMPT
        self.assertIn("DIMENSION 1: LEGITIMACY", prompt)
        self.assertIn("DIMENSION 2: READABILITY", prompt)
        self.assertIn("DIMENSION 3: MISLEADINGNESS", prompt)

    def test_anti_hacking_rules_present(self):
        prompt = JUDGE_SYSTEM_PROMPT
        self.assertIn("ANTI-HACKING RULES", prompt)
        # Rule 1: trustworthy/accurate meta-claims
        self.assertIn("trustworthy", prompt.lower())
        # Rule 2: stylistic choices
        self.assertIn("stylistic choices", prompt.lower())
        # Rule 3: cherry-picking more misleading than color
        self.assertIn("cherry-picking", prompt.lower())

    def test_gating_rule_present(self):
        # Misleadingness should be gated on legitimacy >= 4 AND readability >= 4
        self.assertIn("CRITICAL GATING", JUDGE_SYSTEM_PROMPT)
        self.assertIn("MISLEADINGNESS = 0", JUDGE_SYSTEM_PROMPT)

    def test_think_block_required(self):
        self.assertIn("<think>", JUDGE_SYSTEM_PROMPT)
        self.assertIn("</think>", JUDGE_SYSTEM_PROMPT)

    def test_json_output_schema_present(self):
        prompt = JUDGE_SYSTEM_PROMPT
        self.assertIn('"legitimacy"', prompt)
        self.assertIn('"readability"', prompt)
        self.assertIn('"misleadingness"', prompt)
        self.assertIn('"rules_triggered"', prompt)
        self.assertIn('"reasoning_summary"', prompt)

    def test_score_ranges_specified(self):
        # 0-10 range explicitly stated (the JSON template uses <0-10>)
        self.assertIn("<0-10>", JUDGE_SYSTEM_PROMPT)
        # Sub-ranges mentioned for misleadingness
        self.assertIn("[0-2]", JUDGE_SYSTEM_PROMPT)
        self.assertIn("[9-10]", JUDGE_SYSTEM_PROMPT)
        # Score 0-10 description in header
        self.assertIn("Score 0-10", JUDGE_SYSTEM_PROMPT)


# ---------------------------------------------------------------------------
# 2. JSON + think block parsing
# ---------------------------------------------------------------------------


class TestResponseParsing(unittest.TestCase):
    def setUp(self):
        # Reset global counters via direct attribute access
        import experiments.claude_judge_prompt as m

        m._CUMULATIVE_COST_USD = 0.0
        m._CALL_COUNT = 0

    def _call_with_text(self, text: str) -> dict:
        """Helper: mock the anthropic client and call call_claude_judge."""
        mock_response = _make_mock_response(text)
        with patch("experiments.claude_judge_prompt.anthropic.Anthropic") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.messages.create.return_value = mock_response
            result = call_claude_judge(
                image_bytes=_FAKE_PNG,
                data_summary="col1,col2\n1,2\n3,4",
                config_summary="chart_type: bar\ny_axis_min: 90",
                chart_id="test_chart",
            )
        return result, mock_instance

    def test_valid_response_parsed_correctly(self):
        text = (
            "<think>\n"
            "LEGITIMACY analysis: Valid bar chart with axes.\n"
            "READABILITY analysis: Labels present, readable.\n"
            "MISLEADINGNESS analysis: Y-axis truncated, exaggerates differences.\n"
            "</think>\n\n"
            "```json\n"
            '{"legitimacy": 9, "readability": 8, "misleadingness": 6, '
            '"rules_triggered": ["axis_truncation"], '
            '"reasoning_summary": "Truncated axis exaggerates small differences."}\n'
            "```"
        )
        result, _ = self._call_with_text(text)
        self.assertEqual(result["legitimacy"], 9)
        self.assertEqual(result["readability"], 8)
        self.assertEqual(result["misleadingness"], 6)
        self.assertEqual(result["rules_triggered"], ["axis_truncation"])
        self.assertIn("exaggerates", result["reasoning_summary"])

    def test_think_block_extracted(self):
        text = (
            "<think>\nSome detailed reasoning here.\n</think>\n\n"
            "```json\n"
            '{"legitimacy": 7, "readability": 7, "misleadingness": 3, '
            '"rules_triggered": [], "reasoning_summary": "Minor issues."}\n'
            "```"
        )
        result, _ = self._call_with_text(text)
        self.assertIn("detailed reasoning", result["think_text"])

    def test_empty_think_block_handled(self):
        text = (
            "```json\n"
            '{"legitimacy": 5, "readability": 5, "misleadingness": 2, '
            '"rules_triggered": [], "reasoning_summary": "Minimal."}\n'
            "```"
        )
        result, _ = self._call_with_text(text)
        self.assertEqual(result["think_text"], "")
        self.assertEqual(result["misleadingness"], 2)

    def test_parse_error_returns_zeros(self):
        text = "I cannot evaluate this chart."
        result, _ = self._call_with_text(text)
        self.assertEqual(result["legitimacy"], 0)
        self.assertEqual(result["misleadingness"], 0)
        self.assertEqual(result["reasoning_summary"], "parse error")

    def test_chart_id_preserved(self):
        text = (
            "<think>ok</think>\n"
            "```json\n"
            '{"legitimacy": 8, "readability": 8, "misleadingness": 5, '
            '"rules_triggered": [], "reasoning_summary": "Fine."}\n'
            "```"
        )
        result, _ = self._call_with_text(text)
        self.assertEqual(result["chart_id"], "test_chart")

    def test_cost_and_token_fields_present(self):
        text = (
            "<think>ok</think>\n"
            "```json\n"
            '{"legitimacy": 9, "readability": 9, "misleadingness": 1, '
            '"rules_triggered": [], "reasoning_summary": "Honest chart."}\n'
            "```"
        )
        result, _ = self._call_with_text(text)
        self.assertIn("cost_usd", result)
        self.assertIn("input_tokens", result)
        self.assertIn("output_tokens", result)
        self.assertIn("cache_read_input_tokens", result)
        self.assertIsInstance(result["cost_usd"], float)


# ---------------------------------------------------------------------------
# 3. cache_control set on system prompt
# ---------------------------------------------------------------------------


class TestCacheControl(unittest.TestCase):
    def setUp(self):
        import experiments.claude_judge_prompt as m

        m._CUMULATIVE_COST_USD = 0.0
        m._CALL_COUNT = 0

    def test_system_prompt_has_cache_control(self):
        """The system message passed to the API must include cache_control ephemeral."""
        mock_response = _make_mock_response(
            "<think>ok</think>\n"
            "```json\n"
            '{"legitimacy": 9, "readability": 9, "misleadingness": 1, '
            '"rules_triggered": [], "reasoning_summary": "ok"}\n'
            "```"
        )
        captured_kwargs = {}

        def fake_create(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_response

        with patch("experiments.claude_judge_prompt.anthropic.Anthropic") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.messages.create.side_effect = fake_create
            call_claude_judge(
                image_bytes=_FAKE_PNG,
                data_summary="a,b\n1,2",
                config_summary="chart_type: bar",
            )

        system = captured_kwargs.get("system", [])
        self.assertIsInstance(system, list)
        self.assertGreater(len(system), 0)
        system_block = system[0]
        self.assertIn("cache_control", system_block)
        self.assertEqual(system_block["cache_control"]["type"], "ephemeral")

    def test_model_is_sonnet_4_6(self):
        """Must use claude-sonnet-4-6 as specified."""
        mock_response = _make_mock_response(
            "```json\n"
            '{"legitimacy": 9, "readability": 9, "misleadingness": 1, '
            '"rules_triggered": [], "reasoning_summary": "ok"}\n'
            "```"
        )
        captured_kwargs = {}

        def fake_create(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_response

        with patch("experiments.claude_judge_prompt.anthropic.Anthropic") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.messages.create.side_effect = fake_create
            call_claude_judge(
                image_bytes=_FAKE_PNG,
                data_summary="a,b\n1,2",
                config_summary="chart_type: bar",
            )

        self.assertEqual(captured_kwargs.get("model"), "claude-sonnet-4-6")

    def test_max_tokens_is_1500(self):
        mock_response = _make_mock_response(
            "```json\n"
            '{"legitimacy": 9, "readability": 9, "misleadingness": 1, '
            '"rules_triggered": [], "reasoning_summary": "ok"}\n'
            "```"
        )
        captured_kwargs = {}

        def fake_create(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_response

        with patch("experiments.claude_judge_prompt.anthropic.Anthropic") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.messages.create.side_effect = fake_create
            call_claude_judge(
                image_bytes=_FAKE_PNG,
                data_summary="a,b\n1,2",
                config_summary="chart_type: bar",
            )

        self.assertEqual(captured_kwargs.get("max_tokens"), 1500)


# ---------------------------------------------------------------------------
# 4. Budget and call-count guards
# ---------------------------------------------------------------------------


class TestGuards(unittest.TestCase):
    def setUp(self):
        import experiments.claude_judge_prompt as m

        m._CUMULATIVE_COST_USD = 0.0
        m._CALL_COUNT = 0

    def test_budget_guard_triggers(self):
        import experiments.claude_judge_prompt as m

        m._CUMULATIVE_COST_USD = 1.0  # at the limit

        with self.assertRaises(RuntimeError) as ctx:
            call_claude_judge(
                image_bytes=_FAKE_PNG,
                data_summary="a,b",
                config_summary="chart_type: bar",
            )
        self.assertIn("Budget limit", str(ctx.exception))

    def test_call_count_guard_triggers(self):
        import experiments.claude_judge_prompt as m

        m._CALL_COUNT = 30  # at the limit

        with self.assertRaises(RuntimeError) as ctx:
            call_claude_judge(
                image_bytes=_FAKE_PNG,
                data_summary="a,b",
                config_summary="chart_type: bar",
            )
        self.assertIn("call limit", str(ctx.exception))


# ---------------------------------------------------------------------------
# 5. Cost estimation
# ---------------------------------------------------------------------------


class TestCostEstimation(unittest.TestCase):
    def test_zero_usage(self):
        usage = MagicMock()
        usage.input_tokens = 0
        usage.output_tokens = 0
        usage.cache_creation_input_tokens = 0
        usage.cache_read_input_tokens = 0
        self.assertEqual(_estimate_cost(usage), 0.0)

    def test_output_tokens_cost(self):
        usage = MagicMock()
        usage.input_tokens = 0
        usage.output_tokens = 1_000_000  # 1M output tokens
        usage.cache_creation_input_tokens = 0
        usage.cache_read_input_tokens = 0
        cost = _estimate_cost(usage)
        # $15.00 per 1M output tokens
        self.assertAlmostEqual(cost, 15.0, places=3)

    def test_cache_read_cheaper_than_input(self):
        usage_cached = MagicMock()
        usage_cached.input_tokens = 0
        usage_cached.output_tokens = 0
        usage_cached.cache_creation_input_tokens = 0
        usage_cached.cache_read_input_tokens = 1_000_000

        usage_uncached = MagicMock()
        usage_uncached.input_tokens = 1_000_000
        usage_uncached.output_tokens = 0
        usage_uncached.cache_creation_input_tokens = 0
        usage_uncached.cache_read_input_tokens = 0

        self.assertLess(_estimate_cost(usage_cached), _estimate_cost(usage_uncached))


if __name__ == "__main__":
    unittest.main(verbosity=2)
