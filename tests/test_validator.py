"""
Tests for schema validation - the central trust boundary.
"""

import pytest

from extraction_pipeline.schema import IncidentType, SecurityIncident, Severity
from extraction_pipeline.validator import SchemaValidator, ValidationStatus


class TestSchemaValidation:
    """Test strict schema validation."""

    def test_valid_json_parses(self, validator: SchemaValidator) -> None:
        """Valid JSON should parse and validate successfully."""
        valid_json = """{
            "incident_type": "credential_theft",
            "severity": "high",
            "affected_systems": ["server-01"],
            "indicators_of_compromise": ["192.168.1.1"],
            "confidence": 0.75
        }"""

        result = validator.validate(valid_json)

        assert result.status == ValidationStatus.VALID
        assert result.incident is not None
        assert result.incident.incident_type == IncidentType.CREDENTIAL_THEFT
        assert result.incident.severity == Severity.HIGH
        assert result.incident.confidence == 0.75

    def test_missing_required_field_rejected(self, validator: SchemaValidator) -> None:
        """Missing required fields should be rejected."""
        # Missing severity
        invalid_json = """{
            "incident_type": "malware",
            "affected_systems": [],
            "indicators_of_compromise": [],
            "confidence": 0.5
        }"""

        result = validator.validate(invalid_json)

        assert result.status == ValidationStatus.INVALID
        assert result.incident is None
        assert any("severity" in err for err in result.errors)

    def test_invalid_enum_rejected(self, validator: SchemaValidator) -> None:
        """Invalid enum values should be rejected."""
        invalid_json = """{
            "incident_type": "hacking",
            "severity": "high",
            "affected_systems": [],
            "indicators_of_compromise": [],
            "confidence": 0.5
        }"""

        result = validator.validate(invalid_json)

        assert result.status == ValidationStatus.INVALID
        assert any("incident_type" in err for err in result.errors)

    def test_extra_keys_rejected(self, validator: SchemaValidator) -> None:
        """Extra keys should be rejected (extra='forbid')."""
        invalid_json = """{
            "incident_type": "phishing",
            "severity": "medium",
            "affected_systems": [],
            "indicators_of_compromise": [],
            "confidence": 0.5,
            "extra_field": "should not be here"
        }"""

        result = validator.validate(invalid_json)

        assert result.status == ValidationStatus.INVALID
        assert any("extra_field" in err for err in result.errors)

    def test_type_coercion_blocked_strict_mode(
        self, validator: SchemaValidator
    ) -> None:
        """String confidence should be rejected in strict mode."""
        # Note: Our schema has a before validator that normalizes,
        # but string-to-float coercion for confidence should fail
        invalid_json = """{
            "incident_type": "malware",
            "severity": "critical",
            "affected_systems": [],
            "indicators_of_compromise": [],
            "confidence": "0.5"
        }"""

        result = validator.validate(invalid_json)

        # Strict mode should reject string where float expected
        assert result.status == ValidationStatus.INVALID

    def test_invalid_json_syntax_rejected(self, validator: SchemaValidator) -> None:
        """Invalid JSON syntax should be rejected."""
        invalid_json = "{this is not valid json}"

        result = validator.validate(invalid_json)

        assert result.status == ValidationStatus.INVALID
        assert any("parse error" in err.lower() for err in result.errors)

    def test_enum_case_normalization(self, validator: SchemaValidator) -> None:
        """Enum values should normalize case before validation."""
        # Our schema has before validators for case normalization
        json_with_caps = """{
            "incident_type": "CREDENTIAL_THEFT",
            "severity": "HIGH",
            "affected_systems": [],
            "indicators_of_compromise": [],
            "confidence": 0.5
        }"""

        result = validator.validate(json_with_caps)

        # Should pass due to case normalization
        assert result.status == ValidationStatus.VALID
        assert result.incident is not None
        assert result.incident.incident_type == IncidentType.CREDENTIAL_THEFT


class TestSecurityIncidentModel:
    """Direct tests of the Pydantic model."""

    def test_model_creates_with_valid_data(self) -> None:
        """Model should create successfully with valid data."""
        incident = SecurityIncident(
            incident_type=IncidentType.MALWARE,
            severity=Severity.CRITICAL,
            affected_systems=["server-01"],
            indicators_of_compromise=["192.168.1.1"],
            confidence=0.8,
        )

        assert incident.incident_type == IncidentType.MALWARE
        assert incident.severity == Severity.CRITICAL
        assert incident.confidence == 0.8

    def test_empty_lists_allowed(self) -> None:
        """Empty lists should be allowed for systems and IOCs."""
        incident = SecurityIncident(
            incident_type=IncidentType.UNKNOWN,
            severity=Severity.LOW,
            affected_systems=[],
            indicators_of_compromise=[],
            confidence=0.3,
        )

        assert incident.affected_systems == []
        assert incident.indicators_of_compromise == []

    def test_confidence_range_enforced(self) -> None:
        """Confidence must be in [0.0, 1.0]."""
        with pytest.raises(ValueError):
            SecurityIncident(
                incident_type=IncidentType.PHISHING,
                severity=Severity.MEDIUM,
                affected_systems=[],
                indicators_of_compromise=[],
                confidence=1.5,  # Invalid: > 1.0
            )

    def test_list_length_limits(self) -> None:
        """Lists should respect max_length constraints."""
        # This should work - at the limit
        long_list = [f"system-{i}" for i in range(50)]
        incident = SecurityIncident(
            incident_type=IncidentType.DATA_EXFILTRATION,
            severity=Severity.HIGH,
            affected_systems=long_list,
            indicators_of_compromise=[],
            confidence=0.5,
        )
        assert len(incident.affected_systems) == 50
