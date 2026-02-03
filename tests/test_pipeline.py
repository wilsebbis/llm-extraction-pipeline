"""
Tests for the full extraction pipeline.
"""

import pytest

from extraction_pipeline.llm_extractor import MockLLMExtractor
from extraction_pipeline.pipeline import (
    ExtractionPipeline,
    PipelineStatus,
    create_test_pipeline,
)
from extraction_pipeline.schema import IncidentType, Severity


class TestPipelineDeterministicPath:
    """Test pipeline routing through deterministic path."""

    def test_high_certainty_bypasses_llm(
        self,
        test_pipeline: ExtractionPipeline,
        sample_credential_report: str,
    ) -> None:
        """High certainty inputs should bypass LLM entirely."""
        result = test_pipeline.process(sample_credential_report)

        assert result.status == PipelineStatus.SUCCESS
        assert result.incident is not None
        assert result.metadata is not None
        assert result.metadata.used_llm is False
        assert result.metadata.extraction_path == "deterministic"
        assert result.metadata.tokens_used == 0

    def test_deterministic_path_extracts_iocs(
        self,
        test_pipeline: ExtractionPipeline,
        sample_credential_report: str,
    ) -> None:
        """Deterministic path should extract IOCs from text."""
        result = test_pipeline.process(sample_credential_report)

        assert result.incident is not None
        # Should extract IP and domain from sample
        iocs = result.incident.indicators_of_compromise
        assert any("192.168.1.100" in ioc for ioc in iocs)

    def test_deterministic_path_high_confidence(
        self,
        test_pipeline: ExtractionPipeline,
        sample_credential_report: str,
    ) -> None:
        """Deterministic path should have high confidence."""
        result = test_pipeline.process(sample_credential_report)

        assert result.incident is not None
        # Rule-based extraction should have confidence > 0.6
        assert result.incident.confidence >= 0.6


class TestPipelineLLMPath:
    """Test pipeline routing through LLM path."""

    def test_ambiguous_uses_llm(
        self,
        test_pipeline: ExtractionPipeline,
        sample_ambiguous_report: str,
    ) -> None:
        """Ambiguous inputs should use LLM path."""
        result = test_pipeline.process(sample_ambiguous_report)

        assert result.status == PipelineStatus.SUCCESS
        assert result.metadata is not None
        assert result.metadata.used_llm is True
        assert result.metadata.extraction_path == "llm"
        assert result.metadata.tokens_used > 0

    def test_llm_output_validated(self) -> None:
        """LLM output should pass through schema validation."""
        # Mock returns valid JSON
        mock = MockLLMExtractor(responses={
            "test": """{
                "incident_type": "malware",
                "severity": "high",
                "affected_systems": ["server-01"],
                "indicators_of_compromise": ["10.0.0.1"],
                "confidence": 0.5
            }"""
        })
        pipeline = ExtractionPipeline(llm_extractor=mock)

        result = pipeline.process("test input for llm")

        assert result.status == PipelineStatus.SUCCESS
        assert result.incident is not None
        assert result.incident.incident_type == IncidentType.MALWARE


class TestPipelineRepairPath:
    """Test pipeline repair logic."""

    def test_repairs_markdown_wrapped_json(self) -> None:
        """Should repair markdown-wrapped JSON from LLM."""
        mock = MockLLMExtractor(responses={
            "wrapped": """```json
{
    "incident_type": "phishing",
    "severity": "medium",
    "affected_systems": [],
    "indicators_of_compromise": [],
    "confidence": 0.5
}
```"""
        })
        pipeline = ExtractionPipeline(llm_extractor=mock)

        result = pipeline.process("wrapped test input")

        assert result.status == PipelineStatus.SUCCESS
        assert result.incident is not None
        assert result.metadata is not None
        assert "strip_markdown_fences" in result.metadata.repairs_applied

    def test_repairs_trailing_comma(self) -> None:
        """Should repair trailing commas in LLM output."""
        mock = MockLLMExtractor(responses={
            "comma": """{
                "incident_type": "malware",
                "severity": "critical",
                "affected_systems": ["server-01",],
                "indicators_of_compromise": [],
                "confidence": 0.5
            }"""
        })
        pipeline = ExtractionPipeline(llm_extractor=mock)

        result = pipeline.process("comma test input")

        assert result.status == PipelineStatus.SUCCESS
        assert result.metadata is not None
        assert "fix_trailing_commas" in result.metadata.repairs_applied


class TestPipelineEscalation:
    """Test pipeline escalation on failure."""

    def test_escalates_on_unfixable_json(self) -> None:
        """Should escalate when JSON is unfixable."""
        mock = MockLLMExtractor(responses={
            "broken": "This is not JSON at all, just prose about security."
        })
        pipeline = ExtractionPipeline(llm_extractor=mock)

        result = pipeline.process("broken test input")

        assert result.status == PipelineStatus.ESCALATED
        assert result.incident is None
        assert result.raw_llm_output is not None
        assert len(result.failure_reason) > 0

    def test_escalates_on_invalid_schema(self) -> None:
        """Should escalate when schema validation fails after repair."""
        mock = MockLLMExtractor(responses={
            "invalid": """{
                "incident_type": "not_a_valid_type",
                "severity": "extremely_high",
                "affected_systems": [],
                "indicators_of_compromise": [],
                "confidence": 0.5
            }"""
        })
        pipeline = ExtractionPipeline(llm_extractor=mock)

        result = pipeline.process("invalid test input")

        assert result.status == PipelineStatus.ESCALATED
        assert result.incident is None

    def test_no_infinite_retry_loops(self) -> None:
        """Should not infinitely retry on persistent failures."""
        call_count = 0

        class CountingMock(MockLLMExtractor):
            def extract(self, *args, **kwargs):
                nonlocal call_count
                call_count += 1
                return super().extract(*args, **kwargs)

        mock = CountingMock(responses={
            "failing": "{ broken json"
        })
        pipeline = ExtractionPipeline(llm_extractor=mock)

        result = pipeline.process("failing test input")

        # Should only call LLM once (no retries)
        assert call_count == 1
        assert result.status == PipelineStatus.ESCALATED


class TestPipelineConfidence:
    """Test confidence scoring in pipeline."""

    def test_confidence_penalized_for_repairs(self) -> None:
        """Confidence should be lower when repairs were needed."""
        # Clean output
        mock_clean = MockLLMExtractor(responses={
            "clean": """{
                "incident_type": "malware",
                "severity": "high",
                "affected_systems": [],
                "indicators_of_compromise": [],
                "confidence": 0.5
            }"""
        })

        # Output needing repair
        mock_repair = MockLLMExtractor(responses={
            "repair": """```json
{
    "incident_type": "malware",
    "severity": "high",
    "affected_systems": [],
    "indicators_of_compromise": [],
    "confidence": 0.5
}
```"""
        })

        pipeline_clean = ExtractionPipeline(llm_extractor=mock_clean)
        pipeline_repair = ExtractionPipeline(llm_extractor=mock_repair)

        result_clean = pipeline_clean.process("clean test input")
        result_repair = pipeline_repair.process("repair test input")

        assert result_clean.incident is not None
        assert result_repair.incident is not None

        # Repaired output should have lower confidence
        assert result_repair.incident.confidence < result_clean.incident.confidence

    def test_deterministic_higher_confidence_than_llm(
        self,
        test_pipeline: ExtractionPipeline,
        sample_credential_report: str,
        sample_ambiguous_report: str,
    ) -> None:
        """Deterministic path should have higher confidence than LLM path."""
        result_deterministic = test_pipeline.process(sample_credential_report)
        result_llm = test_pipeline.process(sample_ambiguous_report)

        assert result_deterministic.incident is not None
        assert result_llm.incident is not None

        # Deterministic should have higher confidence
        assert result_deterministic.incident.confidence > result_llm.incident.confidence


class TestPipelineAsync:
    """Test async pipeline operations."""

    @pytest.mark.asyncio
    async def test_async_processing(
        self,
        test_pipeline: ExtractionPipeline,
        sample_malware_report: str,
    ) -> None:
        """Async processing should work correctly."""
        result = await test_pipeline.process_async(sample_malware_report)

        assert result.status == PipelineStatus.SUCCESS
        assert result.incident is not None
