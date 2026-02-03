"""
Pytest configuration and fixtures.

Provides mock components and sample data for testing.
"""

import pytest

from extraction_pipeline.llm_extractor import LLMExtractor, MockLLMExtractor
from extraction_pipeline.pipeline import ExtractionPipeline
from extraction_pipeline.pre_classifier import PreClassifier
from extraction_pipeline.rule_extractor import RuleExtractor
from extraction_pipeline.validator import SchemaValidator
from extraction_pipeline.json_repair import JSONRepairer


# Sample incident reports for testing
SAMPLE_CREDENTIAL_THEFT = """
SECURITY ALERT - P1 - CRITICAL

User credentials compromised for jsmith@company.com via phishing attack.
The attacker stole API keys and passwords exposed in our GitHub repository.
Multiple password hashes were leaked.

Affected systems: prod-server-01, db-primary
Indicators: IP 192.168.1.100, domain evil-site.ru

Action: Reset all credentials immediately. SSN data may have been accessed.
"""

SAMPLE_MALWARE = """
Ransomware detected on workstation WS-042.

The malware encrypted files and demanded payment to bitcoin address bc1qxy2kgdygjrsqtzq2n0yrf239.
MD5 hash of payload: d41d8cd98f00b204e9800998ecf8427e
C2 server: 10.0.0.50

Severity: CRITICAL
"""

SAMPLE_PHISHING = """
User reported suspicious email impersonating IT department.
Clicked on malicious link: https://phishing-site.xyz/login
No credentials entered but endpoint may be compromised.

From: "IT Support" <fake@phish-domain.tk>
"""

SAMPLE_AMBIGUOUS = """
Something weird happened on the network today.
Users reported slow performance and some files went missing.
IT is investigating but no clear cause yet.
"""

SAMPLE_VALID_JSON = """{
  "incident_type": "credential_theft",
  "severity": "high",
  "affected_systems": ["server-01", "db-main"],
  "indicators_of_compromise": ["192.168.1.1", "evil.com"],
  "confidence": 0.5
}"""

SAMPLE_INVALID_JSON_MARKDOWN = """```json
{
  "incident_type": "credential_theft",
  "severity": "high",
  "affected_systems": ["server-01"],
  "indicators_of_compromise": [],
  "confidence": 0.5
}
```"""

SAMPLE_INVALID_JSON_TRAILING_COMMA = """{
  "incident_type": "malware",
  "severity": "critical",
  "affected_systems": ["workstation-01",],
  "indicators_of_compromise": [],
  "confidence": 0.5
}"""

SAMPLE_INVALID_ENUM = """{
  "incident_type": "CREDENTIAL_THEFT",
  "severity": "Very High",
  "affected_systems": [],
  "indicators_of_compromise": [],
  "confidence": 0.5
}"""


@pytest.fixture
def pre_classifier() -> PreClassifier:
    """Fresh pre-classifier instance."""
    return PreClassifier()


@pytest.fixture
def rule_extractor() -> RuleExtractor:
    """Fresh rule extractor instance."""
    return RuleExtractor()


@pytest.fixture
def validator() -> SchemaValidator:
    """Fresh schema validator instance."""
    return SchemaValidator()


@pytest.fixture
def repairer() -> JSONRepairer:
    """Fresh JSON repairer instance."""
    return JSONRepairer()


@pytest.fixture
def mock_llm() -> MockLLMExtractor:
    """Mock LLM extractor with default responses."""
    return MockLLMExtractor(responses={
        "credential": SAMPLE_VALID_JSON,
        "malware": """{
            "incident_type": "malware",
            "severity": "critical",
            "affected_systems": ["WS-042"],
            "indicators_of_compromise": ["d41d8cd98f00b204e9800998ecf8427e"],
            "confidence": 0.5
        }""",
    })


@pytest.fixture
def test_pipeline(mock_llm: MockLLMExtractor) -> ExtractionPipeline:
    """Pipeline with mock LLM for testing."""
    return ExtractionPipeline(llm_extractor=mock_llm)


@pytest.fixture
def sample_credential_report() -> str:
    """Sample credential theft incident report."""
    return SAMPLE_CREDENTIAL_THEFT


@pytest.fixture
def sample_malware_report() -> str:
    """Sample malware incident report."""
    return SAMPLE_MALWARE


@pytest.fixture
def sample_phishing_report() -> str:
    """Sample phishing incident report."""
    return SAMPLE_PHISHING


@pytest.fixture
def sample_ambiguous_report() -> str:
    """Sample ambiguous incident report."""
    return SAMPLE_AMBIGUOUS
