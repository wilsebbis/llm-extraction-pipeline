"""
Deterministic JSON repair strategies.

This module attempts to fix common LLM JSON failures without
re-invoking the LLM. Only ONE repair attempt is allowed to
prevent infinite cost loops.

Common failure modes addressed:
- Markdown code fence wrapping
- Trailing commas
- Prose before/after JSON
- Enum case mismatches
"""

import json
import re
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class RepairResult:
    """Result of repair attempt."""

    repaired: str
    repairs_applied: list[str]
    success: bool


# Repair functions - each takes a string and returns (repaired_string, repair_name or None)
RepairFunc = Callable[[str], tuple[str, str | None]]


def strip_markdown_fences(text: str) -> tuple[str, str | None]:
    """Remove markdown code fences wrapping JSON."""
    # Pattern: ```json ... ``` or ``` ... ```
    pattern = r"^```(?:json)?\s*\n?(.*?)\n?```\s*$"
    match = re.match(pattern, text.strip(), re.DOTALL)
    if match:
        return match.group(1).strip(), "strip_markdown_fences"
    return text, None


def extract_json_block(text: str) -> tuple[str, str | None]:
    """Extract first valid JSON object from text with surrounding prose."""
    # Find the first { and last matching }
    start = text.find("{")
    if start == -1:
        return text, None

    # Track brace depth to find matching close
    depth = 0
    in_string = False
    escape_next = False
    end = -1

    for i, char in enumerate(text[start:], start):
        if escape_next:
            escape_next = False
            continue

        if char == "\\":
            escape_next = True
            continue

        if char == '"' and not escape_next:
            in_string = not in_string
            continue

        if in_string:
            continue

        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break

    if end > start:
        extracted = text[start:end]
        if extracted != text.strip():
            return extracted, "extract_json_block"

    return text, None


def fix_trailing_commas(text: str) -> tuple[str, str | None]:
    """Remove trailing commas before } or ]."""
    # Pattern: comma followed by optional whitespace and } or ]
    pattern = r",(\s*[}\]])"
    fixed = re.sub(pattern, r"\1", text)
    if fixed != text:
        return fixed, "fix_trailing_commas"
    return text, None


def fix_single_quotes(text: str) -> tuple[str, str | None]:
    """Replace single quotes with double quotes (careful with apostrophes)."""
    # Only fix if text has single quotes around keys/values
    # This is a simplified approach - full fix would need proper parsing
    if "'" not in text:
        return text, None

    # Pattern: 'key': or : 'value'
    # Be conservative to avoid breaking apostrophes in text
    pattern = r"'([^']+)'(\s*:)"
    fixed = re.sub(pattern, r'"\1"\2', text)

    pattern2 = r"(:\s*)'([^']+)'"
    fixed = re.sub(pattern2, r'\1"\2"', fixed)

    if fixed != text:
        return fixed, "fix_single_quotes"
    return text, None


def normalize_enum_case(text: str) -> tuple[str, str | None]:
    """Normalize common enum value case issues."""
    replacements = {
        # incident_type normalizations
        '"Credential_Theft"': '"credential_theft"',
        '"CREDENTIAL_THEFT"': '"credential_theft"',
        '"Credential Theft"': '"credential_theft"',
        '"credential-theft"': '"credential_theft"',
        '"Malware"': '"malware"',
        '"MALWARE"': '"malware"',
        '"Phishing"': '"phishing"',
        '"PHISHING"': '"phishing"',
        '"Data_Exfiltration"': '"data_exfiltration"',
        '"DATA_EXFILTRATION"': '"data_exfiltration"',
        '"Data Exfiltration"': '"data_exfiltration"',
        '"data-exfiltration"': '"data_exfiltration"',
        '"Unknown"': '"unknown"',
        '"UNKNOWN"': '"unknown"',
        # severity normalizations
        '"Low"': '"low"',
        '"LOW"': '"low"',
        '"Medium"': '"medium"',
        '"MEDIUM"': '"medium"',
        '"High"': '"high"',
        '"HIGH"': '"high"',
        '"Critical"': '"critical"',
        '"CRITICAL"': '"critical"',
        # Common mistakes
        '"very high"': '"high"',
        '"Very High"': '"high"',
        '"severe"': '"critical"',
        '"Severe"': '"critical"',
    }

    fixed = text
    applied = False

    for old, new in replacements.items():
        if old in fixed:
            fixed = fixed.replace(old, new)
            applied = True

    if applied:
        return fixed, "normalize_enum_case"
    return text, None


def fix_numeric_strings(text: str) -> tuple[str, str | None]:
    """Fix confidence as string instead of number."""
    # Pattern: "confidence": "0.5" -> "confidence": 0.5
    pattern = r'"confidence"\s*:\s*"([0-9.]+)"'

    def replace_with_number(match: re.Match[str]) -> str:
        return f'"confidence": {match.group(1)}'

    fixed = re.sub(pattern, replace_with_number, text)
    if fixed != text:
        return fixed, "fix_numeric_strings"
    return text, None


def strip_prose_wrapper(text: str) -> tuple[str, str | None]:
    """Remove common LLM prose wrappers."""
    wrappers = [
        r"^Here(?:'s| is) the (?:extracted )?(?:JSON|information|data)[:\s]*",
        r"^Based on the (?:report|input|text)[,\s]+(?:here is|I extracted)[:\s]*",
        r"^The extracted (?:JSON|data|information) is[:\s]*",
        r"^Output[:\s]*",
        r"\s*(?:I hope this helps|Let me know if)[^{]*$",
    ]

    fixed = text
    applied = False

    for pattern in wrappers:
        new_text = re.sub(pattern, "", fixed, flags=re.IGNORECASE)
        if new_text != fixed:
            fixed = new_text
            applied = True

    if applied:
        return fixed.strip(), "strip_prose_wrapper"
    return text, None


# Ordered list of repair strategies
REPAIR_STRATEGIES: list[RepairFunc] = [
    strip_markdown_fences,
    strip_prose_wrapper,
    extract_json_block,
    fix_trailing_commas,
    fix_single_quotes,
    normalize_enum_case,
    fix_numeric_strings,
]


class JSONRepairer:
    """
    Deterministic JSON repair engine.

    Key constraint: Only ONE repair attempt allowed to prevent infinite loops.

    Interview talking point:
    "Instead of 'retry with a better prompt', we apply deterministic
    repairs for known failure patterns."
    """

    def __init__(self, strategies: list[RepairFunc] | None = None) -> None:
        """
        Initialize the repairer.

        Args:
            strategies: Custom repair strategies (or use defaults)
        """
        self.strategies = strategies or REPAIR_STRATEGIES

    def attempt_repair(self, raw: str) -> RepairResult:
        """
        Attempt to repair malformed JSON.

        Applies all repair strategies in order, collecting
        which repairs were applied.

        Args:
            raw: Raw (possibly malformed) JSON string

        Returns:
            RepairResult with repaired string and applied repairs
        """
        current = raw
        repairs_applied: list[str] = []

        for strategy in self.strategies:
            repaired, repair_name = strategy(current)
            if repair_name:
                current = repaired
                repairs_applied.append(repair_name)

        # Check if result is valid JSON
        try:
            json.loads(current)
            success = True
        except json.JSONDecodeError:
            success = False

        return RepairResult(
            repaired=current,
            repairs_applied=repairs_applied,
            success=success,
        )


# Singleton instance
_repairer: JSONRepairer | None = None


def get_repairer() -> JSONRepairer:
    """Get the singleton repairer instance."""
    global _repairer
    if _repairer is None:
        _repairer = JSONRepairer()
    return _repairer
