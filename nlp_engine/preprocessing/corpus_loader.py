"""Provenance-preserving loaders for CISA KEV, MITRE ATT&CK STIX, and NVD v2.0."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from nlp_engine.preprocessing.text_cleaner import clean_security_text


@dataclass
class ThreatDocument:
    """Canonical threat-intelligence document with immutable raw-source provenance."""

    document_id: str
    doc_type: str  # "kev_advisory" | "attack_technique" | "attack_mitigation" | "cve_record"
    title: str
    raw_text: str
    clean_text: str
    publisher: str
    source_name: str
    source_url: str
    published_at: str | None
    updated_at: str | None
    retrieved_at: str
    licence: str
    source_version: str
    source_file: str
    source_sha256: str
    structured_metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def load_cisa_kev(path: Path, *, max_docs: int | None = 300) -> list[ThreatDocument]:
    """Parse official CISA KEV JSON feed preserving provenance and due/ransomware metadata."""
    sha = _sha256_file(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    catalog_ver = str(payload.get("catalogVersion", "unknown"))
    retrieved = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    vulns = payload.get("vulnerabilities", [])
    # Sort newest dateAdded first so our bounded sample reflects recent exploited CVEs.
    vulns = sorted(vulns, key=lambda v: str(v.get("dateAdded", "")), reverse=True)
    if max_docs is not None:
        vulns = vulns[:max_docs]

    docs: list[ThreatDocument] = []
    for item in vulns:
        cve_id = str(item.get("cveID", "")).strip()
        vendor = str(item.get("vendorProject", "")).strip()
        product = str(item.get("product", "")).strip()
        name = str(item.get("vulnerabilityName", "")).strip()
        desc = str(item.get("shortDescription", "")).strip()
        action = str(item.get("requiredAction", "")).strip()
        notes = str(item.get("notes", "")).strip()
        raw_text = (
            f"{cve_id} | {vendor} {product} — {name}. "
            f"{desc} Required remediation: {action}. {notes}"
        ).strip()
        docs.append(
            ThreatDocument(
                document_id=f"cisa_kev:{cve_id}",
                doc_type="kev_advisory",
                title=f"{cve_id}: {name}",
                raw_text=raw_text,
                clean_text=clean_security_text(raw_text),
                publisher="CISA (Cybersecurity and Infrastructure Security Agency)",
                source_name="CISA KEV Catalog",
                source_url=f"https://nvd.nist.gov/vuln/detail/{cve_id}",
                published_at=item.get("dateAdded"),
                updated_at=payload.get("dateReleased"),
                retrieved_at=retrieved,
                licence="US Government Public Domain (17 U.S.C. § 105); attribute CISA",
                source_version=catalog_ver,
                source_file=path.name,
                source_sha256=sha,
                structured_metadata={
                    "cve_ids": [cve_id] if cve_id else [],
                    "vendor": vendor,
                    "product": product,
                    "due_date": item.get("dueDate"),
                    "known_ransomware_campaign_use": item.get("knownRansomwareCampaignUse"),
                    "cwes": item.get("cwes", []),
                },
            )
        )
    return docs


def load_mitre_attack_stix(
    path: Path,
    *,
    max_techniques: int | None = 300,
    max_mitigations: int | None = 150,
) -> list[ThreatDocument]:
    """Parse MITRE ATT&CK Enterprise STIX JSON into techniques and mitigations."""
    sha = _sha256_file(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    objects = payload.get("objects", [])
    retrieved = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    docs: list[ThreatDocument] = []
    tech_count = 0
    mit_count = 0

    for obj in objects:
        if obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        obj_type = obj.get("type")
        if obj_type not in ("attack-pattern", "course-of-action"):
            continue

        ext_refs = obj.get("external_references", [])
        mitre_ref = next(
            (r for r in ext_refs if r.get("source_name") == "mitre-attack"),
            None,
        )
        if not mitre_ref:
            continue
        ext_id = str(mitre_ref.get("external_id", "")).strip()
        src_url = str(mitre_ref.get("url", "https://attack.mitre.org/")).strip()
        name = str(obj.get("name", "")).strip()
        desc = str(obj.get("description", "")).strip()
        version = str(obj.get("x_mitre_version", payload.get("spec_version", "unknown")))

        if obj_type == "attack-pattern":
            if max_techniques is not None and tech_count >= max_techniques:
                continue
            tech_count += 1
            tactics = [
                phase.get("phase_name", "")
                for phase in obj.get("kill_chain_phases", [])
                if phase.get("kill_chain_name") == "mitre-attack"
            ]
            platforms = list(obj.get("x_mitre_platforms", []))
            raw_text = (
                f"MITRE ATT&CK Technique {ext_id}: {name}. "
                f"Tactics: {', '.join(tactics)}. "
                f"Platforms: {', '.join(platforms)}. "
                f"{desc}"
            ).strip()
            docs.append(
                ThreatDocument(
                    document_id=f"mitre_attack:{ext_id}",
                    doc_type="attack_technique",
                    title=f"{ext_id}: {name}",
                    raw_text=raw_text,
                    clean_text=clean_security_text(raw_text),
                    publisher="MITRE ATT&CK",
                    source_name="MITRE ATT&CK Enterprise STIX",
                    source_url=src_url,
                    published_at=obj.get("created"),
                    updated_at=obj.get("modified"),
                    retrieved_at=retrieved,
                    licence="Apache 2.0 (MITRE ATT&CK); preserve attribution",
                    source_version=version,
                    source_file=path.name,
                    source_sha256=sha,
                    structured_metadata={
                        "attack_ids": [ext_id],
                        "tactics": tactics,
                        "platforms": platforms,
                        "is_subtechnique": bool(obj.get("x_mitre_is_subtechnique", False)),
                    },
                )
            )
        else:
            if max_mitigations is not None and mit_count >= max_mitigations:
                continue
            mit_count += 1
            raw_text = f"MITRE ATT&CK Mitigation {ext_id}: {name}. {desc}".strip()
            docs.append(
                ThreatDocument(
                    document_id=f"mitre_mitigation:{ext_id}",
                    doc_type="attack_mitigation",
                    title=f"{ext_id}: {name}",
                    raw_text=raw_text,
                    clean_text=clean_security_text(raw_text),
                    publisher="MITRE ATT&CK",
                    source_name="MITRE ATT&CK Enterprise STIX",
                    source_url=src_url,
                    published_at=obj.get("created"),
                    updated_at=obj.get("modified"),
                    retrieved_at=retrieved,
                    licence="Apache 2.0 (MITRE ATT&CK); preserve attribution",
                    source_version=version,
                    source_file=path.name,
                    source_sha256=sha,
                    structured_metadata={"mitigation_ids": [ext_id]},
                )
            )

    return docs


def load_nvd_cves(path: Path) -> list[ThreatDocument]:
    """Parse NVD API v2.0 CVE response JSON preserving CVSS, CWE, and CPE provenance."""
    sha = _sha256_file(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    retrieved = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    version = str(payload.get("version", "2.0"))

    docs: list[ThreatDocument] = []
    for wrapper in payload.get("vulnerabilities", []):
        cve = wrapper.get("cve", {})
        cve_id = str(cve.get("id", "")).strip()
        if not cve_id:
            continue
        descs = cve.get("descriptions", [])
        en_desc = next((d.get("value", "") for d in descs if d.get("lang") == "en"), "")

        cwes: list[str] = []
        for weakness in cve.get("weaknesses", []):
            for wd in weakness.get("description", []):
                val = str(wd.get("value", "")).strip()
                if val.startswith("CWE-"):
                    cwes.append(val)

        cvss_score = None
        cvss_severity = None
        metrics = cve.get("metrics", {})
        for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
            arr = metrics.get(key)
            if arr:
                cvss_data = arr[0].get("cvssData", {})
                cvss_score = cvss_data.get("baseScore")
                cvss_severity = cvss_data.get("baseSeverity") or arr[0].get("baseSeverity")
                break

        raw_text = (
            f"NVD CVE Record {cve_id}. "
            f"Severity: {cvss_severity or 'UNKNOWN'} (CVSS {cvss_score if cvss_score is not None else 'N/A'}). "
            f"Weaknesses: {', '.join(cwes) if cwes else 'None listed'}. "
            f"{en_desc}"
        ).strip()
        docs.append(
            ThreatDocument(
                document_id=f"nvd:{cve_id}",
                doc_type="cve_record",
                title=f"{cve_id} ({cvss_severity or 'UNSCORED'})",
                raw_text=raw_text,
                clean_text=clean_security_text(raw_text),
                publisher="NIST National Vulnerability Database (NVD)",
                source_name="NVD CVE API v2.0",
                source_url=f"https://nvd.nist.gov/vuln/detail/{cve_id}",
                published_at=cve.get("published"),
                updated_at=cve.get("lastModified"),
                retrieved_at=retrieved,
                licence="US Government Public Domain (NVD); attribute NIST",
                source_version=version,
                source_file=path.name,
                source_sha256=sha,
                structured_metadata={
                    "cve_ids": [cve_id],
                    "cwes": sorted(set(cwes)),
                    "cvss_score": cvss_score,
                    "cvss_severity": cvss_severity,
                },
            )
        )
    return docs


def save_corpus_jsonl(docs: list[ThreatDocument], output_path: Path) -> Path:
    """Persist unified ThreatDocument corpus as reproducible JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")
    return output_path


def load_corpus_jsonl(path: Path) -> list[ThreatDocument]:
    """Reload unified ThreatDocument corpus from JSONL."""
    docs: list[ThreatDocument] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            docs.append(ThreatDocument(**json.loads(line)))
    return docs
