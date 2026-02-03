"""
Confidence scoring engine.

Confidence is NOT the LLM's self-reported confidence.
It is computed from observable signals about extraction quality.

Downstream systems use this score to gate trust decisions.
"""

from dataclasses import dataclass


@dataclass
class ConfidenceFactors:
    """Input factors for confidence computation."""

    used_llm: bool
    rule_hits: int
    repairs_applied: int
    schema_complete: bool
    has_affected_systems: bool
    has_iocs: bool
    severity_detected: bool


# Confidence weights
WEIGHTS = {
    # Positive signals
    "rule_hit_base": 0.15,  # Base boost per pattern match
    "rule_hit_max": 0.30,  # Cap on rule-based boost
    "llm_bypass": 0.20,  # Bonus for not using LLM
    "schema_complete": 0.10,  # All required fields present
    "has_systems": 0.10,  # Affected systems extracted
    "has_iocs": 0.10,  # IOCs extracted
    "severity_detected": 0.05,  # Non-default severity
    # Negative signals
    "llm_used": -0.05,  # Penalty for using LLM
    "repair_penalty": -0.10,  # Penalty per repair applied
    "repair_max_penalty": -0.25,  # Cap on repair penalties
}


def compute_confidence(factors: ConfidenceFactors) -> float:
    """
    Compute confidence score from extraction signals.

    Interview talking point:
    "Confidence is not the LLM's confidence. We compute it from
    deterministic rule hits, schema completeness, and repair count."

    Args:
        factors: Observable signals from extraction process

    Returns:
        Confidence score in [0.0, 1.0]
    """
    score = 0.5  # Base confidence

    # Rule-based boosts
    rule_boost = min(
        factors.rule_hits * WEIGHTS["rule_hit_base"],
        WEIGHTS["rule_hit_max"],
    )
    score += rule_boost

    # LLM bypass bonus
    if not factors.used_llm:
        score += WEIGHTS["llm_bypass"]
    else:
        score += WEIGHTS["llm_used"]  # Small penalty

    # Schema completeness
    if factors.schema_complete:
        score += WEIGHTS["schema_complete"]

    # Field presence boosts
    if factors.has_affected_systems:
        score += WEIGHTS["has_systems"]
    if factors.has_iocs:
        score += WEIGHTS["has_iocs"]
    if factors.severity_detected:
        score += WEIGHTS["severity_detected"]

    # Repair penalties
    if factors.repairs_applied > 0:
        repair_penalty = max(
            factors.repairs_applied * WEIGHTS["repair_penalty"],
            WEIGHTS["repair_max_penalty"],
        )
        score += repair_penalty

    # Clamp to valid range
    return round(max(0.0, min(1.0, score)), 3)


def compute_confidence_simple(
    used_llm: bool,
    rule_hits: int,
    repairs_applied: int,
    schema_complete: bool = True,
    has_affected_systems: bool = False,
    has_iocs: bool = False,
    severity_detected: bool = False,
) -> float:
    """
    Simplified interface for confidence computation.

    Args:
        used_llm: Whether LLM was invoked
        rule_hits: Number of deterministic patterns matched
        repairs_applied: Number of JSON repairs applied
        schema_complete: All required fields present
        has_affected_systems: Extracted affected systems
        has_iocs: Extracted IOCs
        severity_detected: Non-default severity detected

    Returns:
        Confidence score in [0.0, 1.0]
    """
    factors = ConfidenceFactors(
        used_llm=used_llm,
        rule_hits=rule_hits,
        repairs_applied=repairs_applied,
        schema_complete=schema_complete,
        has_affected_systems=has_affected_systems,
        has_iocs=has_iocs,
        severity_detected=severity_detected,
    )
    return compute_confidence(factors)
