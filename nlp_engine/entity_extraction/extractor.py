"""Hybrid regex + lexicon entity extractor with explicit uncertainty flagging.

Zero external model download required — serves as an interpretable, auditable Phase 4
baseline before optional spaCy / transformer NER experimentation later.
"""

from __future__ import annotations

import re

# High-precision standard identifier patterns.
_CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
_CWE_RE = re.compile(r"\bCWE-\d{1,5}\b", re.IGNORECASE)
_ATTACK_TECH_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
_MITIGATION_RE = re.compile(r"\bM\d{4}\b")

# Curated transparent dictionaries for vulnerability types, platforms, and common products.
VULN_TYPE_PATTERNS: dict[str, tuple[str, ...]] = {
    "denial_of_service": ("denial of service", "denial-of-service", " dos ", "ddos", "resource exhaustion", "infinite loop"),
    "buffer_overflow": ("buffer overflow", "heap overflow", "stack overflow", "out-of-bounds write"),
    "remote_code_execution": ("remote code execution", "arbitrary code execution", " rce "),
    "sql_injection": ("sql injection", "sqli"),
    "cross_site_scripting": ("cross-site scripting", " xss "),
    "brute_force": ("brute force", "brute-force", "password spraying", "credential stuffing"),
    "privilege_escalation": ("privilege escalation", "elevation of privilege"),
    "authentication_bypass": ("authentication bypass", "improper authentication", "missing authentication"),
    "path_traversal": ("path traversal", "directory traversal"),
    "command_injection": ("command injection", "os command"),
    "information_disclosure": ("information disclosure", "sensitive information", "memory leak"),
    "ssrf": ("server-side request forgery", " ssrf "),
    "deserialization": ("deserialization", "untrusted data"),
}

PLATFORM_PATTERNS: dict[str, tuple[str, ...]] = {
    "Windows": ("windows", "win32", "active directory"),
    "Linux": ("linux", "ubuntu", "debian", "red hat", "centos", "rhel"),
    "macOS": ("macos", "os x", "darwin"),
    "Cloud": ("aws", "azure", "gcp", "google cloud", "saas", "iaas", "office 365"),
    "Containers": ("kubernetes", "docker", "container"),
    "Network": ("cisco", "juniper", "fortinet", "fortigate", "palo alto", "f5", "router", "firewall", "vpn"),
}

PRODUCT_ALIASES: dict[str, str] = {
    "log4j": "Apache Log4j",
    "apache log4j": "Apache Log4j",
    "log4shell": "Apache Log4j",
    "openssl": "OpenSSL",
    "openssh": "OpenSSH",
    "nginx": "NGINX",
    "apache http server": "Apache HTTP Server",
    "httpd": "Apache HTTP Server",
    "exchange server": "Microsoft Exchange Server",
    "sharepoint": "Microsoft SharePoint",
    "confluence": "Atlassian Confluence",
    "jira": "Atlassian Jira",
    "ivanti": "Ivanti",
    "citrix netscaler": "Citrix NetScaler",
    "netscaler": "Citrix NetScaler",
    "fortios": "Fortinet FortiOS",
    "pan-os": "Palo Alto PAN-OS",
    "big-ip": "F5 BIG-IP",
    "chrome": "Google Chrome",
    "firefox": "Mozilla Firefox",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "spring": "Spring Framework",
    "jenkins": "Jenkins",
    "wordpress": "WordPress",
}


def extract_entities(text: str) -> dict[str, object]:
    """Extract cybersecurity entities and record uncertain/ambiguous matches cleanly."""
    padded = f" {text.lower()} "

    cves = sorted({m.group(0).upper() for m in _CVE_RE.finditer(text)})
    cwes = sorted({m.group(0).upper() for m in _CWE_RE.finditer(text)})
    attack_ids = sorted({m.group(0).upper() for m in _ATTACK_TECH_RE.finditer(text)})
    mitigation_ids = sorted({m.group(0).upper() for m in _MITIGATION_RE.finditer(text)})

    vuln_types: list[str] = []
    for canonical, phrases in VULN_TYPE_PATTERNS.items():
        if any(p in padded for p in phrases):
            vuln_types.append(canonical)

    platforms: list[str] = []
    for canonical, phrases in PLATFORM_PATTERNS.items():
        if any(p in padded for p in phrases):
            platforms.append(canonical)

    products_raw: list[str] = []
    products_canonical: set[str] = set()
    uncertain_entities: list[dict[str, str]] = []

    for alias, canonical in PRODUCT_ALIASES.items():
        # Word-boundary search avoids matching substrings like 'spring' inside 'offspring'.
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", padded):
            products_raw.append(alias)
            products_canonical.add(canonical)
            # Flag short ambiguous aliases so downstream reasoning doesn't over-claim.
            if alias in ("spring", "chrome", "dos", "rce"):
                uncertain_entities.append(
                    {
                        "surface": alias,
                        "candidate": canonical,
                        "reason": "ambiguous_common_word_needs_context",
                    }
                )

    return {
        "cve_ids": cves,
        "cwe_ids": cwes,
        "attack_technique_ids": attack_ids,
        "mitigation_ids": mitigation_ids,
        "vulnerability_types": sorted(set(vuln_types)),
        "platforms": sorted(set(platforms)),
        "products_raw": sorted(set(products_raw)),
        "products_canonical": sorted(products_canonical),
        "uncertain_entities": uncertain_entities,
    }


def compute_extraction_prf(
    predicted: list[str],
    gold: list[str],
) -> dict[str, float | int]:
    """Compute exact-match set precision, recall, and F1 for a single document/field."""
    pred_set = {x.upper() if x.upper().startswith(("CVE-", "CWE-", "T", "M")) else x.lower() for x in predicted}
    gold_set = {x.upper() if x.upper().startswith(("CVE-", "CWE-", "T", "M")) else x.lower() for x in gold}
    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if not gold_set else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if not pred_set else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}
