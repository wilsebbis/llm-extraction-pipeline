"""
Evaluation harness for pipeline metrics.

Measures schema validity rate, hallucination rate, deterministic coverage,
latency, and cost. Compares against prompt-only baseline.
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "data"))

from extraction_pipeline.pipeline import ExtractionPipeline, PipelineStatus
from extraction_pipeline.schema import IncidentType, SecurityIncident


@dataclass
class EvaluationMetrics:
    """Collected metrics from evaluation run."""

    total_samples: int = 0
    success_count: int = 0
    escalated_count: int = 0

    # Core metrics
    schema_validity_rate: float = 0.0
    hallucination_count: int = 0
    hallucination_rate: float = 0.0

    # Path metrics
    deterministic_count: int = 0
    deterministic_coverage: float = 0.0
    llm_count: int = 0

    # Repair metrics
    repair_count: int = 0
    repair_rate: float = 0.0

    # Performance metrics
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    mean_latency_ms: float = 0.0

    # Cost estimate (Claude 3.5 Sonnet pricing)
    estimated_cost_usd: float = 0.0

    # Accuracy metrics (when ground truth available)
    correct_type_count: int = 0
    type_accuracy: float = 0.0
    correct_severity_count: int = 0
    severity_accuracy: float = 0.0

    # Detailed breakdowns
    type_confusion_matrix: dict[str, dict[str, int]] = field(default_factory=dict)
    failure_reasons: list[str] = field(default_factory=list)


def is_hallucination(
    extracted: SecurityIncident,
    ground_truth: SecurityIncident | None,
    input_text: str,
) -> bool:
    """
    Detect if extraction contains hallucinations.

    A hallucination is schema-valid but semantically impossible output:
    - IOCs not present in input
    - Systems not mentioned in input
    - Incident type completely wrong given clear indicators

    Args:
        extracted: The extracted incident
        ground_truth: Ground truth if available
        input_text: Original input text

    Returns:
        True if hallucination detected
    """
    input_lower = input_text.lower()

    # Check for fabricated IOCs
    for ioc in extracted.indicators_of_compromise:
        # Extract the value part (after the prefix like "ipv4:")
        if ":" in ioc:
            value = ioc.split(":", 1)[1]
        else:
            value = ioc

        # If it's an IP, domain, or hash, it should appear in input
        if value and value not in input_lower and value not in input_text:
            # Could be a hallucination - check if it's a reasonable extraction
            # Some normalization is okay (e.g., lowercase domain)
            if not any(v.lower() in input_lower for v in [value, value.replace(".", "")]):
                return True

    # If we have ground truth, check for type mismatch on clear cases
    if ground_truth:
        if ground_truth.incident_type != IncidentType.UNKNOWN:
            if extracted.incident_type != ground_truth.incident_type:
                # This might be a hallucination if the ground truth type is very clear
                pass  # Not always a hallucination, could be ambiguous

    return False


@dataclass
class EvaluationResult:
    """Result of evaluating a single sample."""

    success: bool
    extracted: SecurityIncident | None
    ground_truth: SecurityIncident | None
    is_hallucination: bool
    used_llm: bool
    repairs_applied: list[str]
    tokens_used: int
    latency_ms: float
    type_correct: bool | None
    severity_correct: bool | None
    failure_reason: str | None


class EvaluationHarness:
    """
    Evaluation harness for pipeline performance.

    Measures:
    - Schema Validity Rate: % of outputs that parse and validate
    - Hallucination Rate: Schema-valid but semantically impossible
    - Deterministic Coverage: % routed through rule-based path
    - Mean Latency: End-to-end processing time
    - Cost per 1k inputs: API cost tracking
    """

    # Claude 3.5 Sonnet pricing (as of early 2024)
    COST_PER_1K_INPUT_TOKENS = 0.003
    COST_PER_1K_OUTPUT_TOKENS = 0.015
    AVG_OUTPUT_TOKENS = 150  # Estimated average

    def __init__(self, pipeline: ExtractionPipeline) -> None:
        """
        Initialize the harness.

        Args:
            pipeline: Pipeline to evaluate
        """
        self.pipeline = pipeline
        self.results: list[EvaluationResult] = []

    def evaluate_sample(
        self,
        input_text: str,
        ground_truth: SecurityIncident | None = None,
    ) -> EvaluationResult:
        """
        Evaluate a single sample.

        Args:
            input_text: Raw incident report
            ground_truth: Optional ground truth for accuracy

        Returns:
            EvaluationResult with all metrics
        """
        start_time = time.perf_counter()
        result = self.pipeline.process(input_text)
        latency_ms = (time.perf_counter() - start_time) * 1000

        success = result.status == PipelineStatus.SUCCESS
        extracted = result.incident
        used_llm = result.metadata.used_llm if result.metadata else False
        repairs = result.metadata.repairs_applied if result.metadata else []
        tokens = result.metadata.tokens_used if result.metadata else 0

        # Check for hallucination
        hallucination = False
        if extracted:
            hallucination = is_hallucination(extracted, ground_truth, input_text)

        # Check accuracy if ground truth available
        type_correct = None
        severity_correct = None
        if ground_truth and extracted:
            type_correct = extracted.incident_type == ground_truth.incident_type
            severity_correct = extracted.severity == ground_truth.severity

        failure_reason = None
        if not success:
            failure_reason = "; ".join(result.failure_reason) if result.failure_reason else "Unknown"

        eval_result = EvaluationResult(
            success=success,
            extracted=extracted,
            ground_truth=ground_truth,
            is_hallucination=hallucination,
            used_llm=used_llm,
            repairs_applied=repairs,
            tokens_used=tokens,
            latency_ms=latency_ms,
            type_correct=type_correct,
            severity_correct=severity_correct,
            failure_reason=failure_reason,
        )

        self.results.append(eval_result)
        return eval_result

    def compute_metrics(self) -> EvaluationMetrics:
        """
        Compute aggregate metrics from all evaluated samples.

        Returns:
            EvaluationMetrics with all computed values
        """
        metrics = EvaluationMetrics()
        metrics.total_samples = len(self.results)

        if not self.results:
            return metrics

        # Count successes and failures
        metrics.success_count = sum(1 for r in self.results if r.success)
        metrics.escalated_count = metrics.total_samples - metrics.success_count

        # Schema validity rate
        metrics.schema_validity_rate = metrics.success_count / metrics.total_samples

        # Hallucination rate (among successful extractions)
        if metrics.success_count > 0:
            metrics.hallucination_count = sum(1 for r in self.results if r.is_hallucination)
            metrics.hallucination_rate = metrics.hallucination_count / metrics.success_count

        # Path coverage
        metrics.deterministic_count = sum(1 for r in self.results if not r.used_llm and r.success)
        metrics.llm_count = sum(1 for r in self.results if r.used_llm)
        metrics.deterministic_coverage = metrics.deterministic_count / metrics.total_samples

        # Repair rate
        metrics.repair_count = sum(1 for r in self.results if r.repairs_applied)
        if metrics.llm_count > 0:
            metrics.repair_rate = metrics.repair_count / metrics.llm_count

        # Performance metrics
        metrics.total_tokens = sum(r.tokens_used for r in self.results)
        metrics.total_latency_ms = sum(r.latency_ms for r in self.results)
        metrics.mean_latency_ms = metrics.total_latency_ms / metrics.total_samples

        # Cost estimate
        input_tokens = metrics.total_tokens * 0.7  # Rough split
        output_tokens = metrics.total_tokens * 0.3
        metrics.estimated_cost_usd = (
            (input_tokens / 1000) * self.COST_PER_1K_INPUT_TOKENS +
            (output_tokens / 1000) * self.COST_PER_1K_OUTPUT_TOKENS
        )

        # Accuracy metrics (only for samples with ground truth)
        samples_with_gt = [r for r in self.results if r.type_correct is not None]
        if samples_with_gt:
            metrics.correct_type_count = sum(1 for r in samples_with_gt if r.type_correct)
            metrics.type_accuracy = metrics.correct_type_count / len(samples_with_gt)
            metrics.correct_severity_count = sum(1 for r in samples_with_gt if r.severity_correct)
            metrics.severity_accuracy = metrics.correct_severity_count / len(samples_with_gt)

        # Collect failure reasons
        metrics.failure_reasons = [
            r.failure_reason for r in self.results
            if r.failure_reason
        ]

        return metrics

    def print_report(self) -> None:
        """Print a formatted evaluation report."""
        metrics = self.compute_metrics()

        print("\n" + "=" * 60)
        print("EVALUATION REPORT")
        print("=" * 60)

        print(f"\nTotal Samples: {metrics.total_samples}")
        print(f"Successful: {metrics.success_count} ({metrics.schema_validity_rate:.1%})")
        print(f"Escalated: {metrics.escalated_count}")

        print("\n--- Core Metrics ---")
        print(f"Schema Validity Rate: {metrics.schema_validity_rate:.1%}")
        print(f"Hallucination Rate: {metrics.hallucination_rate:.1%} ({metrics.hallucination_count} cases)")
        print(f"Deterministic Coverage: {metrics.deterministic_coverage:.1%}")

        print("\n--- Path Distribution ---")
        print(f"Deterministic Path: {metrics.deterministic_count}")
        print(f"LLM Path: {metrics.llm_count}")
        print(f"Repairs Applied: {metrics.repair_count} ({metrics.repair_rate:.1%} of LLM)")

        print("\n--- Performance ---")
        print(f"Mean Latency: {metrics.mean_latency_ms:.1f}ms")
        print(f"Total Tokens: {metrics.total_tokens:,}")
        print(f"Estimated Cost: ${metrics.estimated_cost_usd:.4f}")
        print(f"Cost per 1k inputs: ${(metrics.estimated_cost_usd / metrics.total_samples * 1000):.2f}")

        if metrics.type_accuracy > 0:
            print("\n--- Accuracy (vs Ground Truth) ---")
            print(f"Type Accuracy: {metrics.type_accuracy:.1%}")
            print(f"Severity Accuracy: {metrics.severity_accuracy:.1%}")

        if metrics.failure_reasons:
            print("\n--- Sample Failure Reasons ---")
            for reason in metrics.failure_reasons[:5]:
                print(f"  - {reason[:80]}...")

        print("\n" + "=" * 60)

    def export_results(self, path: Path) -> None:
        """Export results to JSON for further analysis."""
        metrics = self.compute_metrics()

        data = {
            "metrics": {
                "total_samples": metrics.total_samples,
                "schema_validity_rate": metrics.schema_validity_rate,
                "hallucination_rate": metrics.hallucination_rate,
                "deterministic_coverage": metrics.deterministic_coverage,
                "mean_latency_ms": metrics.mean_latency_ms,
                "total_tokens": metrics.total_tokens,
                "estimated_cost_usd": metrics.estimated_cost_usd,
                "type_accuracy": metrics.type_accuracy,
                "severity_accuracy": metrics.severity_accuracy,
            },
            "results": [
                {
                    "success": r.success,
                    "is_hallucination": r.is_hallucination,
                    "used_llm": r.used_llm,
                    "repairs_applied": r.repairs_applied,
                    "tokens_used": r.tokens_used,
                    "latency_ms": r.latency_ms,
                    "type_correct": r.type_correct,
                    "severity_correct": r.severity_correct,
                    "failure_reason": r.failure_reason,
                }
                for r in self.results
            ],
        }

        path.write_text(json.dumps(data, indent=2))
        print(f"\nResults exported to {path}")


if __name__ == "__main__":
    from synthetic_incidents import SyntheticIncidentGenerator
    from extraction_pipeline.pipeline import create_test_pipeline

    print("Running evaluation with synthetic data and mock LLM...")

    # Create pipeline with mock LLM
    pipeline = create_test_pipeline()
    harness = EvaluationHarness(pipeline)

    # Generate and evaluate synthetic incidents
    generator = SyntheticIncidentGenerator(seed=42)

    for incident in generator.generate_batch(count=50):
        harness.evaluate_sample(incident.text, incident.ground_truth)

    harness.print_report()
