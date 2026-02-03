"""
Rule-based extractor for high-certainty cases.

This module handles extraction when the pre-classifier determines
that deterministic rules can produce reliable output without LLM.

Key principle: The safest LLM output is the one you never request.
"""

import re
from dataclasses import dataclass, field

from extraction_pipeline.pre_classifier import PreClassification
from extraction_pipeline.schema import IncidentType, SecurityIncident, Severity


@dataclass
class IOCPatterns:
    """Compiled patterns for Indicator of Compromise extraction."""

    # IPv4 addresses
    ipv4: re.Pattern[str] = field(
        default_factory=lambda: re.compile(
            r"\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}"
            r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b"
        )
    )

    # IPv6 addresses (simplified)
    ipv6: re.Pattern[str] = field(
        default_factory=lambda: re.compile(
            r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b"
        )
    )

    # Domain names
    domain: re.Pattern[str] = field(
        default_factory=lambda: re.compile(
            r"\b(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+"
            r"(?:com|org|net|io|co|edu|gov|mil|info|biz|xyz|ru|cn|tk)\b"
        )
    )

    # MD5 hashes
    md5: re.Pattern[str] = field(
        default_factory=lambda: re.compile(r"\b[a-fA-F0-9]{32}\b")
    )

    # SHA-1 hashes
    sha1: re.Pattern[str] = field(
        default_factory=lambda: re.compile(r"\b[a-fA-F0-9]{40}\b")
    )

    # SHA-256 hashes
    sha256: re.Pattern[str] = field(
        default_factory=lambda: re.compile(r"\b[a-fA-F0-9]{64}\b")
    )

    # URLs
    url: re.Pattern[str] = field(
        default_factory=lambda: re.compile(
            r"https?://[^\s<>\"']+",
            re.IGNORECASE
        )
    )

    # Email addresses
    email: re.Pattern[str] = field(
        default_factory=lambda: re.compile(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"
        )
    )

    # CVE identifiers
    cve: re.Pattern[str] = field(
        default_factory=lambda: re.compile(r"\bCVE-\d{4}-\d{4,}\b", re.IGNORECASE)
    )


@dataclass
class SystemPatterns:
    """Compiled patterns for affected system extraction."""

    # Server/hostname patterns
    hostname: re.Pattern[str] = field(
        default_factory=lambda: re.compile(
            r"\b(?:server|host|node|vm|container|instance)[:\s-]*([a-zA-Z0-9][-a-zA-Z0-9]{0,62})\b",
            re.IGNORECASE
        )
    )

    # IP-based system references
    system_ip: re.Pattern[str] = field(
        default_factory=lambda: re.compile(
            r"\b(?:system|machine|endpoint|workstation)\s+(?:at\s+)?(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})\b",
            re.IGNORECASE
        )
    )

    # Generic system names
    named_system: re.Pattern[str] = field(
        default_factory=lambda: re.compile(
            r"\b(?:affected|compromised|infected|targeted)\s+(?:system|server|machine)s?[:\s]+([A-Za-z0-9_-]+)",
            re.IGNORECASE
        )
    )

    # Database names
    database: re.Pattern[str] = field(
        default_factory=lambda: re.compile(
            r"\b(?:database|db)[:\s-]*([a-zA-Z0-9_-]+)\b",
            re.IGNORECASE
        )
    )

    # Application names
    application: re.Pattern[str] = field(
        default_factory=lambda: re.compile(
            r"\b(?:application|app|service)[:\s-]*([a-zA-Z0-9_-]+)\b",
            re.IGNORECASE
        )
    )


# Severity keyword mappings
SEVERITY_KEYWORDS: dict[str, Severity] = {
    # Critical
    "critical": Severity.CRITICAL,
    "p1": Severity.CRITICAL,
    "sev1": Severity.CRITICAL,
    "emergency": Severity.CRITICAL,
    "immediate": Severity.CRITICAL,
    # High
    "high": Severity.HIGH,
    "p2": Severity.HIGH,
    "sev2": Severity.HIGH,
    "urgent": Severity.HIGH,
    "severe": Severity.HIGH,
    # Medium
    "medium": Severity.MEDIUM,
    "p3": Severity.MEDIUM,
    "sev3": Severity.MEDIUM,
    "moderate": Severity.MEDIUM,
    # Low
    "low": Severity.LOW,
    "p4": Severity.LOW,
    "sev4": Severity.LOW,
    "minor": Severity.LOW,
    "informational": Severity.LOW,
}


class RuleExtractor:
    """
    Deterministic extraction for high-certainty cases.

    Used when pre-classifier routes input to the deterministic path,
    bypassing LLM entirely. Zero hallucination risk.
    """

    def __init__(self) -> None:
        """Initialize pattern matchers."""
        self.ioc_patterns = IOCPatterns()
        self.system_patterns = SystemPatterns()

    def extract(
        self,
        text: str,
        pre_classification: PreClassification,
    ) -> SecurityIncident:
        """
        Extract a SecurityIncident using deterministic rules.

        Args:
            text: Raw input text
            pre_classification: Results from pre-classifier

        Returns:
            Fully validated SecurityIncident
        """
        incident_type = pre_classification.detected_type or IncidentType.UNKNOWN
        severity = self._extract_severity(text)
        affected_systems = self._extract_systems(text)
        iocs = self._extract_iocs(text)

        # Compute confidence based on rule hits
        base_confidence = pre_classification.confidence_boost
        completeness_bonus = 0.0

        if affected_systems:
            completeness_bonus += 0.15
        if iocs:
            completeness_bonus += 0.15
        if severity != Severity.MEDIUM:  # Non-default severity detected
            completeness_bonus += 0.1

        # Rule-based extraction gets a base boost for not using LLM
        llm_bypass_bonus = 0.2

        confidence = min(1.0, base_confidence + completeness_bonus + llm_bypass_bonus)

        return SecurityIncident(
            incident_type=incident_type,
            severity=severity,
            affected_systems=affected_systems[:50],  # Respect schema limits
            indicators_of_compromise=iocs[:100],
            confidence=round(confidence, 3),
        )

    def _extract_severity(self, text: str) -> Severity:
        """Extract severity from text using keyword matching."""
        text_lower = text.lower()

        # Check keywords in priority order (critical > high > medium > low)
        for keyword, severity in SEVERITY_KEYWORDS.items():
            if keyword in text_lower:
                return severity

        # Default to medium if no keywords found
        return Severity.MEDIUM

    def _extract_systems(self, text: str) -> list[str]:
        """Extract affected system identifiers from text."""
        systems: set[str] = set()

        # Try each system pattern
        for pattern_name in ["hostname", "system_ip", "named_system", "database", "application"]:
            pattern = getattr(self.system_patterns, pattern_name)
            for match in pattern.finditer(text):
                if match.groups():
                    systems.add(match.group(1))
                else:
                    systems.add(match.group(0))

        # Also extract standalone IPs as potential systems
        for match in self.ioc_patterns.ipv4.finditer(text):
            # Only include if context suggests it's a system (not an IOC)
            ip = match.group(0)
            # Check if this IP appears near "server" or "system" keywords
            start = max(0, match.start() - 50)
            context = text[start : match.end() + 20].lower()
            if any(kw in context for kw in ["server", "system", "host", "machine", "endpoint"]):
                systems.add(ip)

        return sorted(systems)

    def _extract_iocs(self, text: str) -> list[str]:
        """Extract Indicators of Compromise from text."""
        iocs: set[str] = set()

        # Extract URLs
        for match in self.ioc_patterns.url.finditer(text):
            iocs.add(f"url:{match.group(0)}")

        # Extract IPs (if not already captured as systems)
        for match in self.ioc_patterns.ipv4.finditer(text):
            iocs.add(f"ipv4:{match.group(0)}")

        # Extract file hashes
        for match in self.ioc_patterns.sha256.finditer(text):
            iocs.add(f"sha256:{match.group(0)}")

        for match in self.ioc_patterns.sha1.finditer(text):
            # Avoid duplicating if also matches sha256
            value = match.group(0)
            if not any(ioc.endswith(value) for ioc in iocs):
                iocs.add(f"sha1:{value}")

        for match in self.ioc_patterns.md5.finditer(text):
            value = match.group(0)
            if not any(ioc.endswith(value) for ioc in iocs):
                iocs.add(f"md5:{value}")

        # Extract domains
        for match in self.ioc_patterns.domain.finditer(text):
            domain = match.group(0)
            # Skip common false positives
            if domain.lower() not in {"example.com", "test.com", "localhost.local"}:
                iocs.add(f"domain:{domain}")

        # Extract email addresses
        for match in self.ioc_patterns.email.finditer(text):
            iocs.add(f"email:{match.group(0)}")

        # Extract CVE identifiers
        for match in self.ioc_patterns.cve.finditer(text):
            iocs.add(match.group(0).upper())

        return sorted(iocs)
