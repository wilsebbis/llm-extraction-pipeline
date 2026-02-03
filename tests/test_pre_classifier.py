"""
Tests for the deterministic pre-classifier.
"""

import pytest

from extraction_pipeline.pre_classifier import (
    ClassificationResult,
    PreClassifier,
)
from extraction_pipeline.schema import IncidentType


class TestPreClassifier:
    """Test pre-classification routing."""

    def test_credential_theft_high_certainty(
        self, pre_classifier: PreClassifier, sample_credential_report: str
    ) -> None:
        """Credential theft reports should route to HIGH_CERTAINTY."""
        result = pre_classifier.classify(sample_credential_report)

        assert result.result == ClassificationResult.HIGH_CERTAINTY
        assert result.detected_type == IncidentType.CREDENTIAL_THEFT
        assert len(result.matched_patterns) >= 2  # Threshold

    def test_malware_high_certainty(
        self, pre_classifier: PreClassifier, sample_malware_report: str
    ) -> None:
        """Malware reports should route to HIGH_CERTAINTY."""
        result = pre_classifier.classify(sample_malware_report)

        assert result.result == ClassificationResult.HIGH_CERTAINTY
        assert result.detected_type == IncidentType.MALWARE
        assert "malware_keyword" in result.matched_patterns or "ransomware_indicator" in result.matched_patterns

    def test_phishing_high_certainty(
        self, pre_classifier: PreClassifier, sample_phishing_report: str
    ) -> None:
        """Phishing reports should route to HIGH_CERTAINTY."""
        result = pre_classifier.classify(sample_phishing_report)

        assert result.result == ClassificationResult.HIGH_CERTAINTY
        assert result.detected_type == IncidentType.PHISHING

    def test_ambiguous_routes_to_llm(
        self, pre_classifier: PreClassifier, sample_ambiguous_report: str
    ) -> None:
        """Ambiguous reports should route to AMBIGUOUS (LLM path)."""
        result = pre_classifier.classify(sample_ambiguous_report)

        assert result.result == ClassificationResult.AMBIGUOUS
        # May or may not have a detected type hint

    def test_empty_input_ambiguous(self, pre_classifier: PreClassifier) -> None:
        """Empty input should route to AMBIGUOUS."""
        result = pre_classifier.classify("")

        assert result.result == ClassificationResult.AMBIGUOUS
        assert result.detected_type is None
        assert result.matched_patterns == []

    def test_confidence_boost_scales_with_matches(
        self, pre_classifier: PreClassifier
    ) -> None:
        """Confidence boost should scale with pattern matches."""
        # Minimal match
        minimal = "password was stolen"
        result_minimal = pre_classifier.classify(minimal)

        # Rich match
        rich = """
        User credentials stolen, password compromised, SSN exposed.
        API key leaked to public repository. Reset link hijacked.
        """
        result_rich = pre_classifier.classify(rich)

        # Rich should have higher confidence boost
        assert result_rich.confidence_boost >= result_minimal.confidence_boost


class TestSeverityDetection:
    """Test severity indicator detection."""

    def test_critical_severity_detected(self, pre_classifier: PreClassifier) -> None:
        """Critical indicators should be detected."""
        text = "CRITICAL incident - P1 - active breach in progress"
        severity, matches = pre_classifier.detect_severity_hints(text)

        assert severity == "critical"
        assert len(matches) > 0

    def test_high_severity_detected(self, pre_classifier: PreClassifier) -> None:
        """High severity indicators should be detected."""
        text = "Urgent security incident affecting production data"
        severity, matches = pre_classifier.detect_severity_hints(text)

        assert severity == "high"

    def test_medium_severity_detected(self, pre_classifier: PreClassifier) -> None:
        """Medium severity indicators should be detected."""
        text = "Moderate risk issue in development environment"
        severity, matches = pre_classifier.detect_severity_hints(text)

        assert severity == "medium"

    def test_no_severity_indicators(self, pre_classifier: PreClassifier) -> None:
        """No indicators should return None."""
        text = "Something happened on the network"
        severity, matches = pre_classifier.detect_severity_hints(text)

        assert severity is None
        assert matches == []


class TestPatternMatching:
    """Test specific pattern matching."""

    def test_ssn_pattern(self, pre_classifier: PreClassifier) -> None:
        """SSN keyword should trigger credential theft."""
        text = "User SSN exposed in database breach"
        result = pre_classifier.classify(text)

        assert IncidentType.CREDENTIAL_THEFT == result.detected_type or \
               "ssn_exposure" in result.matched_patterns

    def test_c2_pattern(self, pre_classifier: PreClassifier) -> None:
        """C2/beacon patterns should trigger malware."""
        text = "Detected beacon traffic to C2 server at 10.0.0.1"
        result = pre_classifier.classify(text)

        assert IncidentType.MALWARE == result.detected_type or \
               "c2_indicator" in result.matched_patterns

    def test_data_exfiltration_pattern(self, pre_classifier: PreClassifier) -> None:
        """Data exfiltration patterns should trigger exfiltration."""
        text = "Data exfiltration detected: unauthorized transfer of sensitive data to external servers"
        result = pre_classifier.classify(text)

        assert result.detected_type == IncidentType.DATA_EXFILTRATION
