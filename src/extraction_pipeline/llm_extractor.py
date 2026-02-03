"""
LLM extraction layer for ambiguous cases.

This module provides a provider-agnostic interface for LLM extraction,
with concrete implementations for OpenAI (with Structured Outputs) and
Anthropic Claude. LLM output is treated as UNTRUSTED TEXT.

Security mitigations:
- User input never enters system prompt directly
- Input is escaped and triple-quoted
- Strict output format constraints via JSON Schema (OpenAI) or prompts (Anthropic)
"""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from extraction_pipeline.schema import IncidentType, Severity


@dataclass
class LLMResult:
    """Raw result from LLM extraction (untrusted)."""

    raw_output: str
    used_llm: bool
    tokens_used: int
    model: str
    provider: str


# Type hints for SDK clients (avoid import at module level for testing)
OpenAIClient = Any
AnthropicClient = Any


# JSON Schema for OpenAI Structured Outputs
# This enforces schema at the API level, not just validation
# NOTE: confidence is EXCLUDED - it's computed by the pipeline, not the LLM
# Interview talking point: "We deliberately prevent the model from outputting
# confidence because it's not an observable signal."
SECURITY_INCIDENT_SCHEMA = {
    "type": "object",
    "properties": {
        "incident_type": {
            "type": "string",
            "enum": ["credential_theft", "malware", "phishing", "data_exfiltration", "unknown"],
            "description": "Primary attack vector or incident category"
        },
        "severity": {
            "type": "string",
            "enum": ["low", "medium", "high", "critical"],
            "description": "Severity level based on impact and urgency indicators"
        },
        "affected_systems": {
            "type": "array",
            "items": {"type": "string", "maxLength": 200},
            "maxItems": 50,
            "description": "Systems explicitly mentioned in the report (must appear in input text)"
        },
        "indicators_of_compromise": {
            "type": "array",
            "items": {"type": "string", "maxLength": 500},
            "maxItems": 100,
            "description": "IOCs explicitly mentioned in the report (must appear in input text)"
        }
    },
    "required": ["incident_type", "severity", "affected_systems", "indicators_of_compromise"],
    "additionalProperties": False
}

# Schema version for auditing
SCHEMA_VERSION = "1.1.0"  # Bumped: removed confidence from LLM output
import hashlib
SCHEMA_HASH = hashlib.sha256(str(SECURITY_INCIDENT_SCHEMA).encode()).hexdigest()[:12]


SYSTEM_PROMPT = """You are a security incident classifier. Your task is to extract structured information from security incident reports.

CRITICAL RULES:
1. Output ONLY valid JSON matching the provided schema
2. Use EXACTLY these incident_type values: credential_theft, malware, phishing, data_exfiltration, unknown
3. Use EXACTLY these severity values: low, medium, high, critical
4. Do NOT invent information - if data is not present in the input, use empty lists
5. Only include IOCs and systems that are EXPLICITLY mentioned in the input text
6. Do NOT output a confidence field - it will be computed by the system

INCIDENT_TYPE SEMANTICS:
- incident_type represents the PRIMARY ATTACK VECTOR, not the downstream effect
- "phishing" = social engineering was the initial access method
- "credential_theft" = credentials were the direct target (e.g., keylogger, credential dump)
- "malware" = malicious software was the primary mechanism
- "data_exfiltration" = data theft was the primary action (not a side effect)

EVIDENCE BINDING RULE (CRITICAL):
- Every item in affected_systems MUST appear as a substring in the input
- Every item in indicators_of_compromise MUST appear as a substring in the input
- If you cannot find explicit text evidence, leave the list empty
- Do NOT infer or generate IOCs that are not explicitly written in the input

If you cannot determine a field with certainty, use:
- incident_type: "unknown"
- severity: "medium"
- affected_systems: []
- indicators_of_compromise: []
"""


USER_PROMPT_TEMPLATE = '''Extract security incident information from the following report.
Output ONLY the JSON object matching the schema, nothing else.

Report:
"""
{input_text}
"""'''


class LLMExtractor(ABC):
    """
    Abstract base class for LLM extraction.

    Provides a provider-agnostic interface for the pipeline.
    Concrete implementations handle provider-specific details.

    Interview talking point:
    "LLM output is untrusted text, not data. It must pass schema validation."
    """

    @abstractmethod
    def extract(self, input_text: str, type_hint: IncidentType | None = None) -> LLMResult:
        """
        Extract security incident information using LLM.

        Args:
            input_text: Raw incident report text
            type_hint: Optional hint from pre-classifier

        Returns:
            LLMResult with raw (untrusted) output
        """
        pass

    async def extract_async(
        self,
        input_text: str,
        type_hint: IncidentType | None = None,
    ) -> LLMResult:
        """
        Async version of extract for pipeline integration.

        Default implementation wraps sync version.
        Override for true async in production.
        """
        return self.extract(input_text, type_hint)

    def _sanitize_input(self, text: str, max_length: int = 10000) -> str:
        """
        Sanitize user input before sending to LLM.

        Mitigations:
        - Truncate to prevent token limit issues
        - Escape triple quotes to prevent prompt escape
        - Strip control characters
        """
        # Truncate
        if len(text) > max_length:
            text = text[:max_length] + "\n[TRUNCATED]"

        # Strip null bytes and other control characters (except newlines)
        text = "".join(
            char for char in text if char == "\n" or char == "\t" or (ord(char) >= 32)
        )

        # Escape triple quotes (potential prompt injection vector)
        # Use raw string for the replacement to get literal backslashes
        text = text.replace('"""', r'\"\"\"')

        return text


class OpenAILLMExtractor(LLMExtractor):
    """
    OpenAI-based extraction with Structured Outputs.

    Uses JSON Schema enforcement at the API level for maximum reliability.
    This is the recommended implementation for production use.

    Interview talking point:
    "OpenAI's Structured Outputs enforce schema at the API level,
    not just through prompt engineering. This aligns with our thesis:
    prompts don't create guarantees; schemas do."
    """

    def __init__(
        self,
        client: OpenAIClient | None = None,
        model: str = "gpt-4o-mini",
        use_structured_outputs: bool = True,
    ) -> None:
        """
        Initialize the OpenAI extractor.

        Args:
            client: OpenAI client instance (or None to create from env)
            model: Model identifier (gpt-4o-mini, gpt-4.1-mini recommended)
            use_structured_outputs: Whether to use JSON Schema enforcement
        """
        self.model = model
        self.use_structured_outputs = use_structured_outputs
        self._client = client

    @property
    def client(self) -> OpenAIClient:
        """Lazy-load OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI

                api_key = os.environ.get("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError(
                        "OPENAI_API_KEY environment variable required"
                    )
                self._client = OpenAI(api_key=api_key)
            except ImportError as e:
                raise ImportError(
                    "openai package required. Install with: pip install openai"
                ) from e
        return self._client

    def extract(self, input_text: str, type_hint: IncidentType | None = None) -> LLMResult:
        """
        Extract using OpenAI with Structured Outputs.

        When use_structured_outputs=True, the response is guaranteed to
        match the JSON schema. This is a hard guarantee from the API,
        not just prompt engineering.
        """
        sanitized = self._sanitize_input(input_text)

        # Build system prompt with optional type hint
        system = SYSTEM_PROMPT
        if type_hint and type_hint != IncidentType.UNKNOWN:
            system += f"\n\nHINT: Pre-analysis suggests this may be a {type_hint.value} incident."

        user_prompt = USER_PROMPT_TEMPLATE.format(input_text=sanitized)

        if self.use_structured_outputs:
            # Use response_format with JSON schema for guaranteed structure
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "security_incident",
                        "strict": True,
                        "schema": SECURITY_INCIDENT_SCHEMA,
                    }
                },
                max_tokens=512,
            )
        else:
            # Fallback to regular JSON mode
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                max_tokens=512,
            )

        raw_output = response.choices[0].message.content
        tokens_used = response.usage.total_tokens

        return LLMResult(
            raw_output=raw_output,
            used_llm=True,
            tokens_used=tokens_used,
            model=self.model,
            provider="openai",
        )


class AnthropicLLMExtractor(LLMExtractor):
    """
    Anthropic Claude-based extraction.

    Uses Claude Sonnet 4.5 with prompt-based JSON constraints.
    Schema enforcement happens at validation layer, not API level.
    """

    def __init__(
        self,
        client: AnthropicClient | None = None,
        model: str = "claude-sonnet-4-5-20250929",
    ) -> None:
        """
        Initialize the Anthropic extractor.

        Args:
            client: Anthropic client instance (or None to create from env)
            model: Model identifier (claude-sonnet-4-5-20250929 recommended)
        """
        self.model = model
        self._client = client

    @property
    def client(self) -> AnthropicClient:
        """Lazy-load Anthropic client."""
        if self._client is None:
            try:
                from anthropic import Anthropic

                api_key = os.environ.get("ANTHROPIC_API_KEY")
                if not api_key:
                    raise ValueError(
                        "ANTHROPIC_API_KEY environment variable required"
                    )
                self._client = Anthropic(api_key=api_key)
            except ImportError as e:
                raise ImportError(
                    "anthropic package required. Install with: pip install anthropic"
                ) from e
        return self._client

    def extract(self, input_text: str, type_hint: IncidentType | None = None) -> LLMResult:
        """
        Extract using Anthropic Claude.

        Note: Unlike OpenAI, Anthropic does not have native JSON schema
        enforcement. Schema validation happens at our validation layer.
        """
        sanitized = self._sanitize_input(input_text)

        system = SYSTEM_PROMPT
        if type_hint and type_hint != IncidentType.UNKNOWN:
            system += f"\n\nHINT: Pre-analysis suggests this may be a {type_hint.value} incident."

        user_prompt = USER_PROMPT_TEMPLATE.format(input_text=sanitized)

        response = self.client.messages.create(
            model=self.model,
            max_tokens=512,
            system=system,
            messages=[{"role": "user", "content": user_prompt}],
        )

        raw_output = response.content[0].text
        tokens_used = response.usage.input_tokens + response.usage.output_tokens

        return LLMResult(
            raw_output=raw_output,
            used_llm=True,
            tokens_used=tokens_used,
            model=self.model,
            provider="anthropic",
        )


class MockLLMExtractor(LLMExtractor):
    """
    Mock LLM extractor for testing.

    Returns deterministic responses based on input patterns.
    No API calls, zero cost.
    """

    def __init__(self, responses: dict[str, str] | None = None) -> None:
        """
        Initialize mock extractor.

        Args:
            responses: Mapping of input patterns to JSON responses
        """
        self.responses = responses or {}
        self.call_count = 0
        self.last_input: str | None = None

    def extract(self, input_text: str, type_hint: IncidentType | None = None) -> LLMResult:
        """Return mock response."""
        self.call_count += 1
        self.last_input = input_text

        # Check for pattern matches
        for pattern, response in self.responses.items():
            if pattern.lower() in input_text.lower():
                return LLMResult(
                    raw_output=response,
                    used_llm=True,
                    tokens_used=100,
                    model="mock",
                    provider="mock",
                )

        # Default response (no confidence - computed by pipeline)
        return LLMResult(
            raw_output="""{
  "incident_type": "unknown",
  "severity": "medium",
  "affected_systems": [],
  "indicators_of_compromise": []
}""",
            used_llm=True,
            tokens_used=50,
            model="mock",
            provider="mock",
        )

    async def extract_async(
        self,
        input_text: str,
        type_hint: IncidentType | None = None,
    ) -> LLMResult:
        """Async mock."""
        return self.extract(input_text, type_hint)


def create_extractor(
    provider: str = "openai",
    model: str | None = None,
    **kwargs: Any,
) -> LLMExtractor:
    """
    Factory function to create the appropriate LLM extractor.

    Args:
        provider: "openai", "anthropic", or "mock"
        model: Model identifier (uses sensible defaults if not specified)
        **kwargs: Additional arguments passed to the extractor

    Returns:
        Configured LLMExtractor instance
    """
    if provider == "openai":
        return OpenAILLMExtractor(
            model=model or "gpt-4o-mini",
            **kwargs,
        )
    elif provider == "anthropic":
        return AnthropicLLMExtractor(
            model=model or "claude-sonnet-4-5-20250929",
            **kwargs,
        )
    elif provider == "mock":
        return MockLLMExtractor(**kwargs)
    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'openai', 'anthropic', or 'mock'.")
