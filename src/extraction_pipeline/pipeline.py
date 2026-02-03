"""
Pipeline orchestrator.

This module coordinates the full extraction pipeline:
1. Pre-classify input
2. Route to deterministic or LLM path
3. Validate output
4. Attempt repair if needed
5. Return result or escalate

Key principle: Fail closed - drop, flag, or escalate. Never fabricate.
"""

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from extraction_pipeline.confidence import ConfidenceFactors, compute_confidence
from extraction_pipeline.json_repair import JSONRepairer, get_repairer
from extraction_pipeline.llm_extractor import LLMExtractor, MockLLMExtractor
from extraction_pipeline.pre_classifier import (
    ClassificationResult,
    PreClassification,
    PreClassifier,
)
from extraction_pipeline.rule_extractor import RuleExtractor
from extraction_pipeline.schema import ExtractionMetadata, SecurityIncident, Severity
from extraction_pipeline.validator import (
    SchemaValidator,
    ValidationStatus,
    get_validator,
)


class PipelineStatus(str, Enum):
    """Final status of pipeline execution."""

    SUCCESS = "success"
    ESCALATED = "escalated"
    DROPPED = "dropped"


@dataclass
class PipelineResult:
    """Complete result from pipeline execution."""

    status: PipelineStatus
    incident: SecurityIncident | None
    metadata: ExtractionMetadata | None
    failure_reason: list[str] = field(default_factory=list)
    raw_llm_output: str | None = None


class ExtractionPipeline:
    """
    Main pipeline orchestrator.

    Interview talking point:
    "The safest LLM output is the one you never request."
    """

    def __init__(
        self,
        llm_extractor: LLMExtractor | None = None,
        pre_classifier: PreClassifier | None = None,
        rule_extractor: RuleExtractor | None = None,
        validator: SchemaValidator | None = None,
        repairer: JSONRepairer | None = None,
        max_retry: int = 1,
    ) -> None:
        """
        Initialize the pipeline.

        Args:
            llm_extractor: LLM extraction component
            pre_classifier: Deterministic pre-classifier
            rule_extractor: Rule-based extractor
            validator: Schema validator
            repairer: JSON repair engine
            max_retry: Maximum repair attempts (default: 1)
        """
        self.llm_extractor = llm_extractor or LLMExtractor()
        self.pre_classifier = pre_classifier or PreClassifier()
        self.rule_extractor = rule_extractor or RuleExtractor()
        self.validator = validator or get_validator()
        self.repairer = repairer or get_repairer()
        self.max_retry = max_retry

    def process(self, input_text: str) -> PipelineResult:
        """
        Process an input through the full extraction pipeline.

        Args:
            input_text: Raw incident report text

        Returns:
            PipelineResult with extracted incident or failure details
        """
        start_time = time.perf_counter()

        # Step 1: Pre-classify
        pre_class = self.pre_classifier.classify(input_text)

        # Step 2: Route based on classification
        if pre_class.result == ClassificationResult.HIGH_CERTAINTY:
            return self._deterministic_path(input_text, pre_class, start_time)
        else:
            return self._llm_path(input_text, pre_class, start_time)

    async def process_async(self, input_text: str) -> PipelineResult:
        """
        Async version of process for batch operations.

        Args:
            input_text: Raw incident report text

        Returns:
            PipelineResult with extracted incident or failure details
        """
        start_time = time.perf_counter()

        # Step 1: Pre-classify
        pre_class = self.pre_classifier.classify(input_text)

        # Step 2: Route based on classification
        if pre_class.result == ClassificationResult.HIGH_CERTAINTY:
            return self._deterministic_path(input_text, pre_class, start_time)
        else:
            return await self._llm_path_async(input_text, pre_class, start_time)

    def _deterministic_path(
        self,
        input_text: str,
        pre_class: PreClassification,
        start_time: float,
    ) -> PipelineResult:
        """Handle extraction via deterministic rules (no LLM)."""
        incident = self.rule_extractor.extract(input_text, pre_class)

        # Compute confidence for rule-based extraction
        confidence = compute_confidence(
            ConfidenceFactors(
                used_llm=False,
                rule_hits=len(pre_class.matched_patterns),
                repairs_applied=0,
                schema_complete=True,
                has_affected_systems=bool(incident.affected_systems),
                has_iocs=bool(incident.indicators_of_compromise),
                severity_detected=incident.severity != Severity.MEDIUM,
            )
        )

        # Override the incident's confidence with our computed value
        incident = SecurityIncident(
            incident_type=incident.incident_type,
            severity=incident.severity,
            affected_systems=incident.affected_systems,
            indicators_of_compromise=incident.indicators_of_compromise,
            confidence=confidence,
        )

        latency_ms = (time.perf_counter() - start_time) * 1000

        metadata = ExtractionMetadata(
            used_llm=False,
            extraction_path="deterministic",
            rule_hits=len(pre_class.matched_patterns),
            repairs_applied=[],
            tokens_used=0,
            latency_ms=round(latency_ms, 2),
        )

        return PipelineResult(
            status=PipelineStatus.SUCCESS,
            incident=incident,
            metadata=metadata,
        )

    def _llm_path(
        self,
        input_text: str,
        pre_class: PreClassification,
        start_time: float,
    ) -> PipelineResult:
        """Handle extraction via LLM with validation and repair."""
        # Step 2b: LLM extraction
        llm_result = self.llm_extractor.extract(
            input_text,
            type_hint=pre_class.detected_type,
        )

        return self._process_llm_output(
            llm_result.raw_output,
            llm_result.tokens_used,
            pre_class,
            start_time,
        )

    async def _llm_path_async(
        self,
        input_text: str,
        pre_class: PreClassification,
        start_time: float,
    ) -> PipelineResult:
        """Async version of LLM path."""
        llm_result = await self.llm_extractor.extract_async(
            input_text,
            type_hint=pre_class.detected_type,
        )

        return self._process_llm_output(
            llm_result.raw_output,
            llm_result.tokens_used,
            pre_class,
            start_time,
        )

    def _process_llm_output(
        self,
        raw_output: str,
        tokens_used: int,
        pre_class: PreClassification,
        start_time: float,
    ) -> PipelineResult:
        """Validate and optionally repair LLM output."""
        # Step 3: Schema validation
        validation = self.validator.validate(raw_output)

        if validation.status == ValidationStatus.VALID and validation.incident:
            return self._success_result(
                validation.incident,
                pre_class,
                tokens_used,
                repairs_applied=[],
                start_time=start_time,
            )

        # Step 4: Attempt repair (only once!)
        repair_result = self.repairer.attempt_repair(raw_output)

        if repair_result.success:
            # Re-validate repaired output
            validation = self.validator.validate_with_repairs(
                repair_result.repaired,
                repair_result.repairs_applied,
            )

            if validation.status in (ValidationStatus.VALID, ValidationStatus.REPAIRED):
                if validation.incident:
                    return self._success_result(
                        validation.incident,
                        pre_class,
                        tokens_used,
                        repairs_applied=repair_result.repairs_applied,
                        start_time=start_time,
                    )

        # Step 5: Escalate - fail closed
        latency_ms = (time.perf_counter() - start_time) * 1000

        return PipelineResult(
            status=PipelineStatus.ESCALATED,
            incident=None,
            metadata=ExtractionMetadata(
                used_llm=True,
                extraction_path="llm_failed",
                rule_hits=len(pre_class.matched_patterns),
                repairs_applied=repair_result.repairs_applied,
                tokens_used=tokens_used,
                latency_ms=round(latency_ms, 2),
            ),
            failure_reason=validation.errors or ["Repair failed"],
            raw_llm_output=raw_output,
        )

    def _success_result(
        self,
        incident: SecurityIncident,
        pre_class: PreClassification,
        tokens_used: int,
        repairs_applied: list[str],
        start_time: float,
    ) -> PipelineResult:
        """Build success result with computed confidence."""
        # Compute confidence based on all factors
        confidence = compute_confidence(
            ConfidenceFactors(
                used_llm=True,
                rule_hits=len(pre_class.matched_patterns),
                repairs_applied=len(repairs_applied),
                schema_complete=True,
                has_affected_systems=bool(incident.affected_systems),
                has_iocs=bool(incident.indicators_of_compromise),
                severity_detected=incident.severity != Severity.MEDIUM,
            )
        )

        # Override confidence with computed value
        incident = SecurityIncident(
            incident_type=incident.incident_type,
            severity=incident.severity,
            affected_systems=incident.affected_systems,
            indicators_of_compromise=incident.indicators_of_compromise,
            confidence=confidence,
        )

        latency_ms = (time.perf_counter() - start_time) * 1000

        metadata = ExtractionMetadata(
            used_llm=True,
            extraction_path="llm",
            rule_hits=len(pre_class.matched_patterns),
            repairs_applied=repairs_applied,
            tokens_used=tokens_used,
            latency_ms=round(latency_ms, 2),
        )

        return PipelineResult(
            status=PipelineStatus.SUCCESS,
            incident=incident,
            metadata=metadata,
        )


def create_test_pipeline(responses: dict[str, str] | None = None) -> ExtractionPipeline:
    """
    Create a pipeline with mock LLM for testing.

    Args:
        responses: Optional mapping of input patterns to mock responses

    Returns:
        ExtractionPipeline with MockLLMExtractor
    """
    mock_extractor = MockLLMExtractor(responses=responses)
    return ExtractionPipeline(llm_extractor=mock_extractor)
