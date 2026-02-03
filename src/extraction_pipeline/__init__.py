"""
Constrained LLM Extraction Pipeline with Deterministic Fallbacks.

A production-style information extraction system that treats LLMs as
probabilistic, adversarial, and unreliable. Enforces strict schema
validation and routes high-certainty cases through rule-based extractors.
"""

__version__ = "0.1.0"

from extraction_pipeline.schema import (
    IncidentType,
    SecurityIncident,
    Severity,
)
from extraction_pipeline.pipeline import ExtractionPipeline, PipelineResult
from extraction_pipeline.llm_extractor import (
    LLMExtractor,
    OpenAILLMExtractor,
    AnthropicLLMExtractor,
    MockLLMExtractor,
    create_extractor,
)

__all__ = [
    "ExtractionPipeline",
    "IncidentType",
    "PipelineResult",
    "SecurityIncident",
    "Severity",
    "LLMExtractor",
    "OpenAILLMExtractor",
    "AnthropicLLMExtractor",
    "MockLLMExtractor",
    "create_extractor",
]

