"""
Tests for JSON repair strategies.
"""

import pytest

from extraction_pipeline.json_repair import (
    JSONRepairer,
    extract_json_block,
    fix_trailing_commas,
    normalize_enum_case,
    strip_markdown_fences,
    strip_prose_wrapper,
)


class TestMarkdownFenceStripping:
    """Test markdown fence removal."""

    def test_strips_json_fence(self) -> None:
        """Should strip ```json fences."""
        text = """```json
{"key": "value"}
```"""
        result, repair = strip_markdown_fences(text)
        assert result == '{"key": "value"}'
        assert repair == "strip_markdown_fences"

    def test_strips_plain_fence(self) -> None:
        """Should strip plain ``` fences."""
        text = """```
{"key": "value"}
```"""
        result, repair = strip_markdown_fences(text)
        assert result == '{"key": "value"}'
        assert repair == "strip_markdown_fences"

    def test_no_fence_unchanged(self) -> None:
        """Text without fences should be unchanged."""
        text = '{"key": "value"}'
        result, repair = strip_markdown_fences(text)
        assert result == text
        assert repair is None


class TestJsonBlockExtraction:
    """Test JSON block extraction from prose."""

    def test_extracts_from_prose(self) -> None:
        """Should extract JSON from surrounding prose."""
        text = """Here is the extracted data:
{"incident_type": "malware", "severity": "high", "affected_systems": [], "indicators_of_compromise": [], "confidence": 0.5}
I hope this helps!"""

        result, repair = extract_json_block(text)
        assert result.startswith('{"incident_type"')
        assert result.endswith("}")
        assert repair == "extract_json_block"

    def test_handles_nested_braces(self) -> None:
        """Should handle nested braces correctly."""
        text = """Output: {"outer": {"inner": "value"}} end"""
        result, repair = extract_json_block(text)
        assert result == '{"outer": {"inner": "value"}}'

    def test_no_json_unchanged(self) -> None:
        """Text without JSON should be unchanged."""
        text = "No JSON here at all"
        result, repair = extract_json_block(text)
        assert result == text
        assert repair is None


class TestTrailingCommaFix:
    """Test trailing comma removal."""

    def test_fixes_trailing_comma_object(self) -> None:
        """Should remove trailing comma before }."""
        text = '{"key": "value",}'
        result, repair = fix_trailing_commas(text)
        assert result == '{"key": "value"}'
        assert repair == "fix_trailing_commas"

    def test_fixes_trailing_comma_array(self) -> None:
        """Should remove trailing comma before ]."""
        text = '{"arr": [1, 2, 3,]}'
        result, repair = fix_trailing_commas(text)
        assert result == '{"arr": [1, 2, 3]}'

    def test_no_trailing_comma_unchanged(self) -> None:
        """Valid JSON should be unchanged."""
        text = '{"key": "value"}'
        result, repair = fix_trailing_commas(text)
        assert result == text
        assert repair is None


class TestEnumNormalization:
    """Test enum case normalization."""

    def test_normalizes_incident_type_caps(self) -> None:
        """Should normalize uppercase incident types."""
        text = '{"incident_type": "CREDENTIAL_THEFT"}'
        result, repair = normalize_enum_case(text)
        assert '"credential_theft"' in result
        assert repair == "normalize_enum_case"

    def test_normalizes_severity_titlecase(self) -> None:
        """Should normalize titlecase severity."""
        text = '{"severity": "High"}'
        result, repair = normalize_enum_case(text)
        assert '"high"' in result

    def test_fixes_very_high_to_high(self) -> None:
        """Should fix 'very high' to 'high'."""
        text = '{"severity": "very high"}'
        result, repair = normalize_enum_case(text)
        assert '"high"' in result

    def test_already_lowercase_unchanged(self) -> None:
        """Already lowercase should be unchanged."""
        text = '{"incident_type": "malware"}'
        result, repair = normalize_enum_case(text)
        assert result == text
        assert repair is None


class TestProseWrapperStripping:
    """Test prose wrapper removal."""

    def test_strips_here_is_prefix(self) -> None:
        """Should strip 'Here is the JSON:' prefix."""
        text = """Here is the extracted JSON:
{"key": "value"}"""
        result, repair = strip_prose_wrapper(text)
        assert result.startswith('{"key"')
        assert repair == "strip_prose_wrapper"

    def test_strips_output_prefix(self) -> None:
        """Should strip 'Output:' prefix."""
        text = """Output:
{"key": "value"}"""
        result, repair = strip_prose_wrapper(text)
        assert result.strip().startswith('{"key"')


class TestJSONRepairer:
    """Test the full repair pipeline."""

    def test_repairs_markdown_and_trailing_comma(self, repairer: JSONRepairer) -> None:
        """Should apply multiple repairs."""
        text = """```json
{
    "incident_type": "credential_theft",
    "severity": "high",
    "affected_systems": ["server-01",],
    "indicators_of_compromise": [],
    "confidence": 0.5
}
```"""
        result = repairer.attempt_repair(text)

        assert result.success
        assert "strip_markdown_fences" in result.repairs_applied
        assert "fix_trailing_commas" in result.repairs_applied

    def test_repairs_enum_case(self, repairer: JSONRepairer) -> None:
        """Should normalize enum case."""
        text = """{
    "incident_type": "MALWARE",
    "severity": "Critical",
    "affected_systems": [],
    "indicators_of_compromise": [],
    "confidence": 0.5
}"""
        result = repairer.attempt_repair(text)

        assert result.success
        assert "normalize_enum_case" in result.repairs_applied
        assert '"malware"' in result.repaired
        assert '"critical"' in result.repaired

    def test_unfixable_returns_failure(self, repairer: JSONRepairer) -> None:
        """Unfixable JSON should return failure."""
        text = "This is just prose, no JSON at all"
        result = repairer.attempt_repair(text)

        assert not result.success

    def test_already_valid_json(self, repairer: JSONRepairer) -> None:
        """Already valid JSON should pass through."""
        text = '{"key": "value"}'
        result = repairer.attempt_repair(text)

        assert result.success
        assert result.repairs_applied == []  # No repairs needed
