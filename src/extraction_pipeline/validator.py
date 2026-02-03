"""
Schema validation layer - the central trust boundary.

LLM output is untrusted text until it passes validation here.
This module rejects malformed, incomplete, or schema-violating output.

Evidence binding: Extracted IOCs and systems must appear in the source input.
"""

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import ValidationError

from extraction_pipeline.schema import SecurityIncident


class ValidationStatus(str, Enum):
    """Result of schema validation."""

    VALID = "valid"
    INVALID = "invalid"
    REPAIRED = "repaired"


@dataclass
class ValidationResult:
    """Complete validation result with metadata."""

    status: ValidationStatus
    incident: SecurityIncident | None
    errors: list[str] = field(default_factory=list)
    repairs_applied: list[str] = field(default_factory=list)
    evidence_warnings: list[str] = field(default_factory=list)
    raw_parsed: dict[str, Any] | None = None


class SchemaValidator:
    """
    Schema validator - the CENTRAL TRUST BOUNDARY.

    Includes evidence binding to detect hallucinations by verifying
    that extracted IOCs and systems actually appear in the source text.

    Interview talking point:
    "Prompts don't create guarantees. Schema validation does."
    """

    def __init__(self, strict_evidence: bool = False) -> None:
        """
        Initialize the validator.

        Args:
            strict_evidence: If True, reject extractions where IOCs/systems
                           are not found in source text (hallucination detection).
                           If False, just flag them as warnings.
        """
        self.strict_evidence = strict_evidence

    def validate(self, raw_json: str) -> ValidationResult:
        """
        Validate raw JSON string against SecurityIncident schema.

        Rejection criteria:
        - Invalid JSON syntax
        - Missing required fields
        - Invalid enum values
        - Type mismatches (strict mode)
        - Extra keys (extra="forbid")

        Args:
            raw_json: Raw JSON string from LLM (untrusted)

        Returns:
            ValidationResult with status and any errors
        """
        # Step 1: Parse JSON
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as e:
            return ValidationResult(
                status=ValidationStatus.INVALID,
                incident=None,
                errors=[f"JSON parse error: {e.msg} at position {e.pos}"],
            )

        if not isinstance(parsed, dict):
            return ValidationResult(
                status=ValidationStatus.INVALID,
                incident=None,
                errors=[f"Expected JSON object, got {type(parsed).__name__}"],
                raw_parsed=None,
            )

        # Step 2: Validate against schema
        try:
            incident = SecurityIncident.model_validate(parsed)
            return ValidationResult(
                status=ValidationStatus.VALID,
                incident=incident,
                raw_parsed=parsed,
            )
        except ValidationError as e:
            # Collect all validation errors
            errors = self._format_validation_errors(e)
            return ValidationResult(
                status=ValidationStatus.INVALID,
                incident=None,
                errors=errors,
                raw_parsed=parsed,
            )

    def validate_with_evidence(
        self,
        raw_json: str,
        source_text: str,
    ) -> ValidationResult:
        """
        Validate JSON AND check evidence binding.

        Evidence binding: Every extracted IOC and affected system should
        appear as a substring in the source text. Items that don't appear
        are flagged as potential hallucinations.

        Args:
            raw_json: Raw JSON string from LLM (untrusted)
            source_text: Original input text for evidence checking

        Returns:
            ValidationResult with evidence warnings
        """
        result = self.validate(raw_json)

        if result.status != ValidationStatus.VALID or result.incident is None:
            return result

        # Check evidence binding
        warnings = []
        hallucinated_items: list[str] = []
        source_lower = source_text.lower()

        # Check affected systems
        for system in result.incident.affected_systems:
            if not self._find_evidence(system, source_lower):
                warnings.append(f"affected_system '{system}' not found in source text")
                hallucinated_items.append(system)

        # Check IOCs
        for ioc in result.incident.indicators_of_compromise:
            if not self._find_evidence(ioc, source_lower):
                warnings.append(f"IOC '{ioc}' not found in source text")
                hallucinated_items.append(ioc)

        # Cross-field validation: critical severity should have evidence
        if result.incident.severity == "critical":
            if not result.incident.affected_systems and not result.incident.indicators_of_compromise:
                warnings.append(
                    "severity='critical' but no affected_systems or IOCs provided"
                )

        result.evidence_warnings = warnings

        # In strict mode, reject if hallucinations detected
        if self.strict_evidence and hallucinated_items:
            result.status = ValidationStatus.INVALID
            result.errors.append(
                f"Evidence binding failed: {len(hallucinated_items)} items not found in source"
            )

        return result

    def validate_with_repairs(
        self,
        raw_json: str,
        repairs_applied: list[str],
    ) -> ValidationResult:
        """
        Validate JSON that has already had repairs applied.

        Args:
            raw_json: Repaired JSON string
            repairs_applied: List of repairs that were applied

        Returns:
            ValidationResult with REPAIRED status if successful
        """
        result = self.validate(raw_json)

        if result.status == ValidationStatus.VALID:
            # Mark as repaired since we applied fixes
            return ValidationResult(
                status=ValidationStatus.REPAIRED,
                incident=result.incident,
                repairs_applied=repairs_applied,
                raw_parsed=result.raw_parsed,
            )

        # Still invalid even after repairs
        result.repairs_applied = repairs_applied
        return result

    def validate_with_repairs_and_evidence(
        self,
        raw_json: str,
        source_text: str,
        repairs_applied: list[str],
    ) -> ValidationResult:
        """
        Combined validation with repairs and evidence binding.

        Args:
            raw_json: Repaired JSON string
            source_text: Original input text for evidence checking
            repairs_applied: List of repairs that were applied

        Returns:
            ValidationResult with REPAIRED status if successful
        """
        result = self.validate_with_evidence(raw_json, source_text)

        if result.status == ValidationStatus.VALID:
            return ValidationResult(
                status=ValidationStatus.REPAIRED,
                incident=result.incident,
                repairs_applied=repairs_applied,
                evidence_warnings=result.evidence_warnings,
                raw_parsed=result.raw_parsed,
            )

        result.repairs_applied = repairs_applied
        return result

    def _find_evidence(self, item: str, source_lower: str) -> bool:
        """
        Check if extracted item appears in source text.

        Handles common variations:
        - Case insensitive
        - With/without prefixes (ipv4:, domain:, sha256:, etc.)
        - Domain/IP fragments
        """
        item_lower = item.lower()

        # Direct substring match
        if item_lower in source_lower:
            return True

        # Strip common IOC prefixes and try again
        for prefix in ["ipv4:", "ipv6:", "domain:", "sha256:", "sha1:", "md5:", "url:", "email:"]:
            if item_lower.startswith(prefix):
                stripped = item_lower[len(prefix):]
                if stripped in source_lower:
                    return True

        # For IPs, try matching with common separators
        if re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$", item):
            if item in source_lower:
                return True

        return False

    def _format_validation_errors(self, error: ValidationError) -> list[str]:
        """Format Pydantic validation errors for logging/audit."""
        formatted: list[str] = []

        for err in error.errors():
            location = ".".join(str(loc) for loc in err["loc"])
            msg = err["msg"]
            err_type = err["type"]

            # Sanitize: don't include actual invalid values in error messages
            # to prevent log injection with malicious input
            formatted.append(f"{location}: {msg} (type={err_type})")

        return formatted


# Singleton instance for convenience
_validator: SchemaValidator | None = None


def get_validator(strict_evidence: bool = False) -> SchemaValidator:
    """Get the singleton validator instance."""
    global _validator
    if _validator is None:
        _validator = SchemaValidator(strict_evidence=strict_evidence)
    return _validator
