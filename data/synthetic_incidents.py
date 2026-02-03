"""
Synthetic incident data generator.

Generates test data based on MITRE ATT&CK patterns and real-world
incident report structures. Labels are defined manually, not by LLM.

Key principle: You don't outsource truth to the model.
"""

import random
from dataclasses import dataclass
from typing import Iterator

from extraction_pipeline.schema import IncidentType, SecurityIncident, Severity


@dataclass
class SyntheticIncident:
    """A synthetic incident with ground truth labels."""

    text: str
    ground_truth: SecurityIncident
    source_template: str


# Templates for each incident type
# Based on MITRE ATT&CK descriptions and CISA advisory patterns

CREDENTIAL_TEMPLATES = [
    {
        "template": """SECURITY ALERT - {severity_word} - Credential Theft Detected

User {user} credentials were compromised via {method}.
{detail}

Affected Systems: {systems}
Indicators of Compromise:
{iocs}

Recommended Actions: Immediately reset all credentials and enable MFA.
""",
        "methods": [
            "phishing email",
            "keylogger malware",
            "brute force attack",
            "password spray attack",
            "credential stuffing",
        ],
        "details": [
            "The attacker accessed the corporate VPN using stolen credentials.",
            "API keys were found exposed in a public GitHub repository.",
            "Password hash dump was detected on the dark web.",
            "OTP codes were intercepted via SIM swapping attack.",
        ],
    },
    {
        "template": """Incident Report: Unauthorized Access

Date: {date}
Classification: Credential Compromise
Severity: {severity_word}

Summary:
{detail}

Investigation found that {user}'s account was used to access {systems}.
The following IOCs were identified: {iocs}
""",
        "methods": ["social engineering", "password reuse", "insider threat"],
        "details": [
            "Suspicious login from unusual geographic location.",
            "Multiple failed login attempts followed by successful access.",
            "Credential harvesting via fake login page.",
        ],
    },
]

MALWARE_TEMPLATES = [
    {
        "template": """MALWARE INCIDENT - {severity_word}

{malware_type} detected on endpoint {systems}.

Technical Details:
- SHA256: {sha256}
- C2 Server: {c2_ip}
- {detail}

The malware was {delivery_method}. Immediate containment required.
""",
        "malware_types": ["Ransomware", "Trojan", "Banking malware", "RAT", "Worm"],
        "delivery_methods": [
            "delivered via malicious email attachment",
            "downloaded from compromised website",
            "spread via removable media",
            "installed by previous compromise",
        ],
        "details": [
            "Files encrypted with .locked extension, ransom note displayed.",
            "Keylogging and screen capture functionality observed.",
            "Lateral movement detected across network segment.",
            "Data exfiltration to external server detected.",
        ],
    },
    {
        "template": """Security Operations Center - Malware Alert

Priority: {severity_word}
Type: {malware_type}
Affected: {systems}

We detected beacon traffic to {c2_ip}. The payload hash is {sha256}.

{detail}

Recommend isolating affected systems immediately.
""",
        "malware_types": ["Cobalt Strike beacon", "Emotet", "TrickBot", "QakBot"],
        "delivery_methods": ["phishing campaign", "drive-by download"],
        "details": [
            "Process injection into legitimate Windows services.",
            "Persistence via scheduled task and registry modification.",
            "Credential dumping via LSASS memory access.",
        ],
    },
]

PHISHING_TEMPLATES = [
    {
        "template": """Phishing Incident Report

Severity: {severity_word}

A {phishing_type} targeting {target_desc} was detected.

Malicious URL: {url}
Sender: {sender}
Subject: {subject}

{detail}

{outcome}
""",
        "phishing_types": ["spear-phishing campaign", "credential harvesting attack", "BEC attempt"],
        "target_descs": ["finance department", "executive team", "IT administrators", "all employees"],
        "subjects": [
            "Urgent: Password Reset Required",
            "Invoice #12345 - Payment Overdue",
            "Your account has been suspended",
            "Shared document from CEO",
        ],
        "details": [
            "The email impersonated the IT helpdesk and requested credentials.",
            "Malicious attachment contained macro-enabled document.",
            "Link redirected to fake login page mimicking corporate SSO.",
        ],
        "outcomes": [
            "3 users clicked the link, 1 entered credentials.",
            "No users interacted with the malicious content.",
            "Credentials were compromised for 2 accounts.",
            "Email was quarantined before delivery to most users.",
        ],
    },
]

EXFILTRATION_TEMPLATES = [
    {
        "template": """DATA EXFILTRATION ALERT - {severity_word}

Unauthorized data transfer detected.

Source: {systems}
Destination: {dest_ip}
Volume: {volume}
Data Type: {data_type}

{detail}

This may constitute a {regulation} violation.
""",
        "data_types": ["customer PII", "financial records", "intellectual property", "employee data"],
        "volumes": ["500MB", "2.3GB", "15GB", "unknown"],
        "regulations": ["GDPR", "HIPAA", "PCI-DSS", "SOX"],
        "details": [
            "Data was compressed and encrypted before transfer.",
            "Transfer occurred outside business hours via TLS.",
            "Cloud storage API was abused for data staging.",
            "DNS tunneling detected for covert channel.",
        ],
    },
]

# Common data elements
USERS = ["jsmith", "agarcia", "mwilson", "rchen", "kpatel", "bjohnson", "admin", "svc_backup"]
SYSTEMS = [
    "prod-web-01", "db-primary", "file-server", "dc-01", "vpn-gateway",
    "workstation-042", "laptop-cfo", "citrix-01", "exchange-01", "jenkins-build"
]
DOMAINS = ["evil-domain.ru", "malware-c2.tk", "phishing-site.xyz", "data-exfil.cn", "bad-actor.io"]


def random_ip() -> str:
    """Generate a random IP address."""
    return f"{random.randint(1, 254)}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}"


def random_sha256() -> str:
    """Generate a random SHA256 hash."""
    import hashlib
    return hashlib.sha256(str(random.random()).encode()).hexdigest()


def random_email() -> str:
    """Generate a random email address."""
    return f"{random.choice(USERS)}@{random.choice(['fake-corp.com', 'phish-domain.tk', 'attacker.io'])}"


class SyntheticIncidentGenerator:
    """
    Generate synthetic security incidents for testing.

    Ground truth labels are deterministic based on template.
    LLM is NOT used for labeling - we define truth.
    """

    def __init__(self, seed: int | None = None) -> None:
        """
        Initialize the generator.

        Args:
            seed: Random seed for reproducibility
        """
        if seed is not None:
            random.seed(seed)

    def generate_credential_theft(self, severity: Severity = Severity.HIGH) -> SyntheticIncident:
        """Generate a credential theft incident."""
        template_data = random.choice(CREDENTIAL_TEMPLATES)
        template = template_data["template"]

        systems = random.sample(SYSTEMS, random.randint(1, 3))
        iocs = [
            f"ipv4:{random_ip()}",
            f"domain:{random.choice(DOMAINS)}",
        ]
        if random.random() > 0.5:
            iocs.append(f"email:{random_email()}")

        text = template.format(
            severity_word=severity.value.upper(),
            user=random.choice(USERS),
            method=random.choice(template_data["methods"]),
            detail=random.choice(template_data["details"]),
            systems=", ".join(systems),
            iocs="\n".join(f"- {ioc}" for ioc in iocs),
            date="2024-01-15",
        )

        ground_truth = SecurityIncident(
            incident_type=IncidentType.CREDENTIAL_THEFT,
            severity=severity,
            affected_systems=systems,
            indicators_of_compromise=iocs,
            confidence=1.0,  # Ground truth
        )

        return SyntheticIncident(
            text=text,
            ground_truth=ground_truth,
            source_template="credential_theft",
        )

    def generate_malware(self, severity: Severity = Severity.CRITICAL) -> SyntheticIncident:
        """Generate a malware incident."""
        template_data = random.choice(MALWARE_TEMPLATES)
        template = template_data["template"]

        systems = random.sample(SYSTEMS, random.randint(1, 2))
        sha256 = random_sha256()
        c2_ip = random_ip()

        iocs = [
            f"sha256:{sha256}",
            f"ipv4:{c2_ip}",
        ]

        text = template.format(
            severity_word=severity.value.upper(),
            malware_type=random.choice(template_data["malware_types"]),
            systems=", ".join(systems),
            sha256=sha256,
            c2_ip=c2_ip,
            detail=random.choice(template_data["details"]),
            delivery_method=random.choice(template_data["delivery_methods"]),
        )

        ground_truth = SecurityIncident(
            incident_type=IncidentType.MALWARE,
            severity=severity,
            affected_systems=systems,
            indicators_of_compromise=iocs,
            confidence=1.0,
        )

        return SyntheticIncident(
            text=text,
            ground_truth=ground_truth,
            source_template="malware",
        )

    def generate_phishing(self, severity: Severity = Severity.MEDIUM) -> SyntheticIncident:
        """Generate a phishing incident."""
        template_data = random.choice(PHISHING_TEMPLATES)
        template = template_data["template"]

        url = f"https://{random.choice(DOMAINS)}/login?ref={random.randint(1000, 9999)}"
        sender = random_email()

        iocs = [
            f"url:{url}",
            f"email:{sender}",
            f"domain:{random.choice(DOMAINS)}",
        ]

        text = template.format(
            severity_word=severity.value.upper(),
            phishing_type=random.choice(template_data["phishing_types"]),
            target_desc=random.choice(template_data["target_descs"]),
            url=url,
            sender=sender,
            subject=random.choice(template_data["subjects"]),
            detail=random.choice(template_data["details"]),
            outcome=random.choice(template_data["outcomes"]),
        )

        ground_truth = SecurityIncident(
            incident_type=IncidentType.PHISHING,
            severity=severity,
            affected_systems=[],  # Phishing typically doesn't have specific systems
            indicators_of_compromise=iocs,
            confidence=1.0,
        )

        return SyntheticIncident(
            text=text,
            ground_truth=ground_truth,
            source_template="phishing",
        )

    def generate_exfiltration(self, severity: Severity = Severity.CRITICAL) -> SyntheticIncident:
        """Generate a data exfiltration incident."""
        template_data = random.choice(EXFILTRATION_TEMPLATES)
        template = template_data["template"]

        systems = random.sample(SYSTEMS, random.randint(1, 2))
        dest_ip = random_ip()

        iocs = [
            f"ipv4:{dest_ip}",
        ]

        text = template.format(
            severity_word=severity.value.upper(),
            systems=", ".join(systems),
            dest_ip=dest_ip,
            volume=random.choice(template_data["volumes"]),
            data_type=random.choice(template_data["data_types"]),
            detail=random.choice(template_data["details"]),
            regulation=random.choice(template_data["regulations"]),
        )

        ground_truth = SecurityIncident(
            incident_type=IncidentType.DATA_EXFILTRATION,
            severity=severity,
            affected_systems=systems,
            indicators_of_compromise=iocs,
            confidence=1.0,
        )

        return SyntheticIncident(
            text=text,
            ground_truth=ground_truth,
            source_template="data_exfiltration",
        )

    def generate_batch(
        self,
        count: int = 100,
        distribution: dict[IncidentType, float] | None = None,
    ) -> Iterator[SyntheticIncident]:
        """
        Generate a batch of synthetic incidents.

        Args:
            count: Number of incidents to generate
            distribution: Relative frequency of each type (defaults to equal)

        Yields:
            SyntheticIncident instances
        """
        if distribution is None:
            distribution = {
                IncidentType.CREDENTIAL_THEFT: 0.30,
                IncidentType.MALWARE: 0.25,
                IncidentType.PHISHING: 0.30,
                IncidentType.DATA_EXFILTRATION: 0.15,
            }

        generators = {
            IncidentType.CREDENTIAL_THEFT: self.generate_credential_theft,
            IncidentType.MALWARE: self.generate_malware,
            IncidentType.PHISHING: self.generate_phishing,
            IncidentType.DATA_EXFILTRATION: self.generate_exfiltration,
        }

        types = list(distribution.keys())
        weights = [distribution[t] for t in types]

        for _ in range(count):
            incident_type = random.choices(types, weights=weights)[0]
            severity = random.choices(
                [Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL],
                weights=[0.1, 0.3, 0.4, 0.2],
            )[0]
            yield generators[incident_type](severity)


if __name__ == "__main__":
    # Demo: generate a few sample incidents
    gen = SyntheticIncidentGenerator(seed=42)

    print("=" * 60)
    print("SAMPLE CREDENTIAL THEFT INCIDENT")
    print("=" * 60)
    incident = gen.generate_credential_theft()
    print(incident.text)
    print(f"\nGround Truth: {incident.ground_truth}")

    print("\n" + "=" * 60)
    print("SAMPLE MALWARE INCIDENT")
    print("=" * 60)
    incident = gen.generate_malware()
    print(incident.text)
    print(f"\nGround Truth: {incident.ground_truth}")
