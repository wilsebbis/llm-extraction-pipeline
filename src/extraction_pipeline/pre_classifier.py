"""
Deterministic pre-classifier for routing inputs.

This module determines whether an input can be handled by rule-based
extraction (HIGH_CERTAINTY) or requires LLM processing (AMBIGUOUS).

Key principle: Use LLM only when deterministic methods fail.
"""

import re
from dataclasses import dataclass
from enum import Enum

from extraction_pipeline.schema import IncidentType


class ClassificationResult(str, Enum):
    """Pre-classification routing decision."""

    HIGH_CERTAINTY = "high_certainty"
    AMBIGUOUS = "ambiguous"


@dataclass
class PreClassification:
    """Result of pre-classification with metadata."""

    result: ClassificationResult
    detected_type: IncidentType | None
    matched_patterns: list[str]
    confidence_boost: float


# Pattern definitions for each incident type
# These are compiled once at module load for performance

CREDENTIAL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(password|credential|login|auth)\w*\b.*\b(stolen|leaked|compromised|exposed)\b",
            re.IGNORECASE,
        ),
        "credential_compromise",
    ),
    (
        re.compile(r"\bcredentials?\s+compromised\b", re.IGNORECASE),
        "credential_compromise_direct",
    ),
    (
        re.compile(r"\b(OTP|2FA|MFA|one.?time.?password)\b.*\b(intercept|stolen|bypass)\b", re.IGNORECASE),
        "mfa_bypass",
    ),
    (
        re.compile(r"\bSSN\b|\bsocial\s+security\s+number\b", re.IGNORECASE),
        "ssn_exposure",
    ),
    (
        re.compile(r"\b(api.?key|secret.?key|access.?token)\b.*\b(exposed|leaked|stolen|public)\b", re.IGNORECASE),
        "api_key_leak",
    ),
    (
        re.compile(r"\bstole\b.*\b(api|key|credential|password)\b", re.IGNORECASE),
        "theft_keyword",
    ),
    (
        re.compile(r"\breset\s+(link|password|token)\b.*\b(stolen|hijack|intercept)\b", re.IGNORECASE),
        "reset_hijack",
    ),
    (
        re.compile(r"\breset\s+all\s+credentials\b", re.IGNORECASE),
        "credential_reset_action",
    ),
]

MALWARE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\b(ransomware|trojan|worm|virus|malware)\b", re.IGNORECASE),
        "malware_keyword",
    ),
    (
        re.compile(r"\b(encrypted|locked)\s+files?\b.*\b(ransom|bitcoin|payment)\b", re.IGNORECASE),
        "ransomware_indicator",
    ),
    (
        re.compile(r"\bC2\b|\bcommand\s+and\s+control\b|\bbeacon\b", re.IGNORECASE),
        "c2_indicator",
    ),
    (
        re.compile(r"\b(payload|backdoor|rootkit|keylogger)\b", re.IGNORECASE),
        "malware_variant",
    ),
]

PHISHING_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\b(suspicious|malicious)\s+(email|link|URL|message)\b", re.IGNORECASE),
        "suspicious_message",
    ),
    (
        re.compile(r"\b(impersonat|spoof|fake)\w*\s+(email|domain|sender|website)\b", re.IGNORECASE),
        "impersonation",
    ),
    (
        re.compile(r"\b(phish|spear.?phish)\w*\b", re.IGNORECASE),
        "phishing_keyword",
    ),
    (
        re.compile(r"\bclicked\s+(on\s+)?(suspicious|malicious|unknown)\s+link\b", re.IGNORECASE),
        "link_click",
    ),
]

EXFILTRATION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\b(data\s+exfil|exfiltrat)\w*\b", re.IGNORECASE),
        "exfiltration_keyword",
    ),
    (
        re.compile(r"\b(data|file|document)\s+(theft|stolen|leaked)\w*\b", re.IGNORECASE),
        "data_theft",
    ),
    (
        re.compile(r"\b(unauthorized|suspicious)\s+(download|transfer|upload)\b", re.IGNORECASE),
        "unauthorized_transfer",
    ),
    (
        re.compile(r"\b(sensitive|confidential|PII|PHI)\s+data\b.*\b(exposed|leaked|sent|transfer)\b", re.IGNORECASE),
        "sensitive_data_leak",
    ),
    (
        re.compile(r"\blarge\s+(volume|amount)\s+(of\s+)?(data|files)\b.*\b(transfer|sent|moved)\b", re.IGNORECASE),
        "bulk_transfer",
    ),
]

# Severity indicator patterns
CRITICAL_INDICATORS: list[re.Pattern[str]] = [
    re.compile(r"\b(critical|P1|SEV1|emergency|immediate)\b", re.IGNORECASE),
    re.compile(r"\b(active\s+breach|ongoing\s+attack)\b", re.IGNORECASE),
    re.compile(r"\b(CEO|CFO|executive|board)\s+(targeted|compromised)\b", re.IGNORECASE),
]

HIGH_INDICATORS: list[re.Pattern[str]] = [
    re.compile(r"\b(high|P2|SEV2|urgent)\b", re.IGNORECASE),
    re.compile(r"\b(production|customer)\s+(data|system)\b", re.IGNORECASE),
]

MEDIUM_INDICATORS: list[re.Pattern[str]] = [
    re.compile(r"\b(medium|P3|SEV3|moderate)\b", re.IGNORECASE),
    re.compile(r"\b(development|staging|test)\s+(environment|system)\b", re.IGNORECASE),
]


# Minimum pattern matches required for HIGH_CERTAINTY classification
HIGH_CERTAINTY_THRESHOLD = 2


class PreClassifier:
    """
    Deterministic pre-classifier for routing extraction requests.

    Interview talking point:
    "Regex + keyword detection is cheaper, faster, fully auditable,
    and has zero hallucination risk."
    """

    def __init__(self, threshold: int = HIGH_CERTAINTY_THRESHOLD) -> None:
        """
        Initialize the pre-classifier.

        Args:
            threshold: Minimum pattern matches for HIGH_CERTAINTY classification
        """
        self.threshold = threshold
        self._pattern_map: dict[IncidentType, list[tuple[re.Pattern[str], str]]] = {
            IncidentType.CREDENTIAL_THEFT: CREDENTIAL_PATTERNS,
            IncidentType.MALWARE: MALWARE_PATTERNS,
            IncidentType.PHISHING: PHISHING_PATTERNS,
            IncidentType.DATA_EXFILTRATION: EXFILTRATION_PATTERNS,
        }

    def classify(self, text: str) -> PreClassification:
        """
        Classify input text to determine extraction routing.

        Args:
            text: Raw input text (incident report, alert, etc.)

        Returns:
            PreClassification with routing decision and metadata
        """
        all_matches: list[str] = []
        type_scores: dict[IncidentType, int] = {}

        # Check patterns for each incident type
        for incident_type, patterns in self._pattern_map.items():
            matches = self._check_patterns(text, patterns)
            if matches:
                type_scores[incident_type] = len(matches)
                all_matches.extend(matches)

        # Determine classification
        if not type_scores:
            return PreClassification(
                result=ClassificationResult.AMBIGUOUS,
                detected_type=None,
                matched_patterns=[],
                confidence_boost=0.0,
            )

        # Find dominant type
        best_type = max(type_scores, key=lambda t: type_scores[t])
        best_score = type_scores[best_type]

        if best_score >= self.threshold:
            # High certainty - use rule-based extraction
            confidence_boost = min(0.3, best_score * 0.1)
            return PreClassification(
                result=ClassificationResult.HIGH_CERTAINTY,
                detected_type=best_type,
                matched_patterns=all_matches,
                confidence_boost=confidence_boost,
            )

        # Ambiguous - needs LLM
        return PreClassification(
            result=ClassificationResult.AMBIGUOUS,
            detected_type=best_type,  # Hint for LLM context
            matched_patterns=all_matches,
            confidence_boost=0.0,
        )

    def _check_patterns(
        self,
        text: str,
        patterns: list[tuple[re.Pattern[str], str]],
    ) -> list[str]:
        """Check text against a list of patterns, returning matched pattern names."""
        matches: list[str] = []
        for pattern, name in patterns:
            if pattern.search(text):
                matches.append(name)
        return matches

    def detect_severity_hints(self, text: str) -> tuple[str | None, list[str]]:
        """
        Detect severity indicators in text.

        Returns:
            Tuple of (suggested_severity, matched_indicators)
        """
        matches: list[str] = []

        for pattern in CRITICAL_INDICATORS:
            if pattern.search(text):
                matches.append(f"critical:{pattern.pattern}")
                return ("critical", matches)

        for pattern in HIGH_INDICATORS:
            if pattern.search(text):
                matches.append(f"high:{pattern.pattern}")

        if matches:
            return ("high", matches)

        for pattern in MEDIUM_INDICATORS:
            if pattern.search(text):
                matches.append(f"medium:{pattern.pattern}")
                return ("medium", matches)

        return (None, [])
