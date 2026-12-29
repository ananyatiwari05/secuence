"""Repeatable RAG ingestion reusing Phase 4 provenance-preserving loaders.

Expands MITRE ATT&CK Enterprise ingestion to ALL non-revoked/non-deprecated techniques
and mitigations (fixing Phase 4's 350-technique cap that missed T1046!), plus CISA KEV
and NVD API v2.0 CVE records.
"""

from __future__ import annotations

from pathlib import Path

from nlp_engine.entity_extraction.extractor import extract_entities
from nlp_engine.preprocessing.corpus_loader import (
    ThreatDocument,
    load_cisa_kev,
    load_mitre_attack_stix,
    load_nvd_cves,
    save_corpus_jsonl,
)


def ingest_full_rag_corpus(
    raw_dir: Path,
    *,
    max_kev: int | None = 500,
    max_techniques: int | None = None,
    max_mitigations: int | None = None,
    output_jsonl: Path | None = None,
) -> list[dict[str, object]]:
    """Load, tag with entities, and optionally persist full provenance-tracked corpus."""
    docs: list[ThreatDocument] = []

    kev_path = raw_dir / "cisa_kev.json"
    if kev_path.is_file():
        docs.extend(load_cisa_kev(kev_path, max_docs=max_kev))

    mitre_path = raw_dir / "mitre_enterprise_attack.json"
    if mitre_path.is_file():
        docs.extend(
            load_mitre_attack_stix(
                mitre_path,
                max_techniques=max_techniques,
                max_mitigations=max_mitigations,
            )
        )

    nvd_path = raw_dir / "nvd_sample.json"
    if nvd_path.is_file():
        docs.extend(load_nvd_cves(nvd_path))

    if not docs:
        raise FileNotFoundError(f"No threat-intel source files found in {raw_dir}")

    if output_jsonl is not None:
        save_corpus_jsonl(docs, output_jsonl)

    records: list[dict[str, object]] = []
    for doc in docs:
        ents = extract_entities(doc.clean_text)
        # Preserve explicit separation between authoritative primary IDs and prose mentions.
        primary_cves = list(doc.structured_metadata.get("cve_ids", []))
        primary_attack = list(doc.structured_metadata.get("attack_ids", []))
        primary_mits = list(doc.structured_metadata.get("mitigation_ids", []))
        records.append(
            {
                **doc.to_dict(),
                "primary_cve_ids": primary_cves,
                "primary_attack_ids": primary_attack,
                "primary_mitigation_ids": primary_mits,
                "extracted_entities": ents,
            }
        )
    return records
