"""
Strict Pydantic v2 schema definitions.

This module defines the trust boundary for LLM output validation.
All fields use strict mode to reject type coercion and extra fields.
"""

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator


class IncidentType(str, Enum):
    """Security incident classification types."""

    CREDENTIAL_THEFT = "credential_theft"
    MALWARE = "malware"
    PHISHING = "phishing"
    DATA_EXFILTRATION = "data_exfiltration"
    UNKNOWN = "unknown"


class Severity(str, Enum):
    """Incident severity levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# Constrained string types to prevent DoS via unbounded input
ShortString = Annotated[str, Field(min_length=1, max_length=256)]
IOCString = Annotated[str, Field(min_length=1, max_length=512)]


class SecurityIncident(BaseModel):
    """
    Strict schema for security incident reports.

    This is the TRUST BOUNDARY - LLM output is untrusted text until
    it successfully validates against this schema.

    Design decisions:
    - extra="forbid": Reject LLM-invented fields
    - strict=True: Block type coercion (string "0.5" ≠ float 0.5)
    - Constrained list lengths: Prevent unbounded array attacks
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        use_enum_values=True,
        str_strip_whitespace=True,
    )

    incident_type: IncidentType
    severity: Severity
    affected_systems: list[ShortString] = Field(
        default_factory=list,
        max_length=50,
        description="List of affected system identifiers",
    )
    indicators_of_compromise: list[IOCString] = Field(
        default_factory=list,
        max_length=100,
        description="IOCs: IPs, domains, file hashes, etc.",
    )
    confidence: float = Field(
        default=0.5,  # Default value - pipeline will compute and override
        ge=0.0,
        le=1.0,
        description="Pipeline-computed confidence score (NOT from LLM output)",
    )

    @field_validator("incident_type", mode="before")
    @classmethod
    def coerce_incident_type(cls, v: str | IncidentType) -> IncidentType:
        """Allow case-insensitive enum matching before strict validation."""
        if isinstance(v, str):
            normalized = v.lower().replace(" ", "_").replace("-", "_")
            try:
                return IncidentType(normalized)
            except ValueError:
                # Let strict validation handle the error
                pass
        return v  # type: ignore[return-value]

    @field_validator("severity", mode="before")
    @classmethod
    def coerce_severity(cls, v: str | Severity) -> Severity:
        """Allow case-insensitive enum matching before strict validation."""
        if isinstance(v, str):
            normalized = v.lower().strip()
            try:
                return Severity(normalized)
            except ValueError:
                pass
        return v  # type: ignore[return-value]

    @field_validator("affected_systems", "indicators_of_compromise", mode="before")
    @classmethod
    def ensure_list(cls, v: list[str] | str | None) -> list[str]:
        """Normalize single strings to lists."""
        if v is None:
            return []
        if isinstance(v, str):
            return [v] if v.strip() else []
        return v


class ExtractionMetadata(BaseModel):
    """Metadata about the extraction process for audit trails."""

    model_config = ConfigDict(strict=True, extra="forbid")

    used_llm: bool = Field(description="Whether LLM was invoked")
    extraction_path: str = Field(description="'deterministic' or 'llm'")
    rule_hits: int = Field(ge=0, description="Number of deterministic patterns matched")
    repairs_applied: list[str] = Field(
        default_factory=list,
        description="List of JSON repairs applied",
    )
    tokens_used: int = Field(ge=0, default=0, description="LLM tokens consumed")
    latency_ms: float = Field(ge=0.0, description="End-to-end processing time")
