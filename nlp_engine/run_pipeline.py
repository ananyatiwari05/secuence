"""End-to-end Phase 4 NLP threat-intelligence pipeline & evaluation CLI."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from nlp_engine.document_classification.classifier import evaluate_doc_classifiers
from nlp_engine.entity_extraction.extractor import compute_extraction_prf, extract_entities
from nlp_engine.preprocessing.corpus_loader import (
    load_cisa_kev,
    load_mitre_attack_stix,
    load_nvd_cves,
    save_corpus_jsonl,
)
from nlp_engine.semantic_analysis.similarity import ThreatSimilarityIndex


def _audit_entity_extraction_against_structured_gold(docs) -> dict[str, object]:
    """Evaluate extractor exact-match P/R/F1 against authoritative structured source IDs."""
    # Gold CVEs come from CISA KEV + NVD structured metadata; gold ATT&CK IDs from STIX.
    cve_tp = cve_fp = cve_fn = 0
    att_tp = att_fp = att_fn = 0
    cve_docs = 0
    att_docs = 0
    fp_examples: list[dict[str, object]] = []

    for doc in docs:
        ents = extract_entities(doc.clean_text)
        gold_cves = list(doc.structured_metadata.get("cve_ids", []))
        if gold_cves:
            cve_docs += 1
            res = compute_extraction_prf(ents["cve_ids"], gold_cves)
            cve_tp += res["tp"]
            cve_fp += res["fp"]
            cve_fn += res["fn"]
            if res["fp"] > 0 and len(fp_examples) < 5:
                fp_examples.append(
                    {
                        "document_id": doc.document_id,
                        "gold_cves": gold_cves,
                        "pred_cves": ents["cve_ids"],
                        "note": "Extra CVEs cited in description/notes (not necessarily wrong in prose, flagged as extra vs primary ID).",
                    }
                )
        gold_att = list(doc.structured_metadata.get("attack_ids", []))
        if gold_att:
            att_docs += 1
            # Count whether the document's own primary ATT&CK ID is recalled;
            # extra ATT&CK IDs in prose cross-references are expected, so report recall & exact primary hit.
            primary = gold_att[0].upper()
            if primary in set(ents["attack_technique_ids"]):
                att_tp += 1
            else:
                att_fn += 1

    cve_p = cve_tp / (cve_tp + cve_fp) if (cve_tp + cve_fp) > 0 else 0.0
    cve_r = cve_tp / (cve_tp + cve_fn) if (cve_tp + cve_fn) > 0 else 0.0
    cve_f1 = 2 * cve_p * cve_r / (cve_p + cve_r) if (cve_p + cve_r) > 0 else 0.0
    att_r = att_tp / (att_tp + att_fn) if (att_tp + att_fn) > 0 else 0.0
    return {
        "cve_primary_id_eval": {
            "documents_evaluated": cve_docs,
            "tp": cve_tp,
            "fp_extra_prose_cves": cve_fp,
            "fn": cve_fn,
            "precision_vs_primary": round(cve_p, 4),
            "recall_vs_primary": round(cve_r, 4),
            "f1_vs_primary": round(cve_f1, 4),
            "extra_cve_examples": fp_examples,
        },
        "attack_primary_id_recall": {
            "documents_evaluated": att_docs,
            "primary_recalled": att_tp,
            "missed": att_fn,
            "recall": round(att_r, 4),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SECUENCE Phase 4 NLP Pipeline")
    parser.add_argument("--raw-dir", type=Path, default=Path("datasets/threat_intel/raw"))
    parser.add_argument("--corpus-out", type=Path, default=Path("datasets/threat_intel/processed/corpus.jsonl"))
    parser.add_argument("--entities-out", type=Path, default=Path("datasets/threat_intel/processed/entities.jsonl"))
    parser.add_argument("--results-json", type=Path, default=Path("experiments/nlp_phase4_results.json"))
    parser.add_argument("--max-kev", type=int, default=300)
    parser.add_argument("--max-techniques", type=int, default=300)
    parser.add_argument("--max-mitigations", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    docs = []
    source_counts: dict[str, int] = {}

    kev_path = args.raw_dir / "cisa_kev.json"
    if kev_path.is_file():
        kev_docs = load_cisa_kev(kev_path, max_docs=args.max_kev)
        docs.extend(kev_docs)
        source_counts["cisa_kev"] = len(kev_docs)

    mitre_path = args.raw_dir / "mitre_enterprise_attack.json"
    if mitre_path.is_file():
        mitre_docs = load_mitre_attack_stix(
            mitre_path,
            max_techniques=args.max_techniques,
            max_mitigations=args.max_mitigations,
        )
        docs.extend(mitre_docs)
        source_counts["mitre_attack_stix"] = len(mitre_docs)

    nvd_path = args.raw_dir / "nvd_sample.json"
    if nvd_path.is_file():
        nvd_docs = load_nvd_cves(nvd_path)
        docs.extend(nvd_docs)
        source_counts["nvd_api_v2"] = len(nvd_docs)

    if not docs:
        raise FileNotFoundError(f"No threat-intel source JSON files found in {args.raw_dir}")

    save_corpus_jsonl(docs, args.corpus_out)

    # Run entity extraction across corpus and save structured JSONL.
    args.entities_out.parent.mkdir(parents=True, exist_ok=True)
    total_ents = Counter()
    uncertain_total = 0
    vuln_type_freq = Counter()
    platform_freq = Counter()
    product_freq = Counter()

    with args.entities_out.open("w", encoding="utf-8") as fh:
        for doc in docs:
            ents = extract_entities(doc.clean_text)
            total_ents["cve_ids"] += len(ents["cve_ids"])
            total_ents["cwe_ids"] += len(ents["cwe_ids"])
            total_ents["attack_technique_ids"] += len(ents["attack_technique_ids"])
            total_ents["mitigation_ids"] += len(ents["mitigation_ids"])
            total_ents["vulnerability_types"] += len(ents["vulnerability_types"])
            total_ents["platforms"] += len(ents["platforms"])
            total_ents["products_canonical"] += len(ents["products_canonical"])
            uncertain_total += len(ents["uncertain_entities"])
            vuln_type_freq.update(ents["vulnerability_types"])
            platform_freq.update(ents["platforms"])
            product_freq.update(ents["products_canonical"])
            fh.write(
                json.dumps(
                    {
                        "document_id": doc.document_id,
                        "doc_type": doc.doc_type,
                        "source_url": doc.source_url,
                        "entities": ents,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    doc_type_counts = dict(Counter(d.doc_type for d in docs))
    cls_eval = evaluate_doc_classifiers(
        [d.clean_text for d in docs],
        [d.doc_type for d in docs],
        test_size=0.25,
        seed=args.seed,
    )
    ner_eval = _audit_entity_extraction_against_structured_gold(docs)

    # Transparent TF-IDF cosine similarity check across paraphrased queries.
    sim_index = ThreatSimilarityIndex(
        [d.document_id for d in docs],
        [d.clean_text for d in docs],
        [d.title for d in docs],
    )
    sample_queries = [
        "distributed flood causing service unavailability and resource exhaustion",
        "repeated password guessing login attempts against SSH or FTP",
        "scanning network ports to discover running services",
        "remote code execution flaw exploited by ransomware",
    ]
    similarity_samples = {
        q: sim_index.query(q, top_k=3) for q in sample_queries
    }

    # Build a small provenance table (unique source metadata).
    provenance_summary = {}
    for d in docs:
        if d.source_name not in provenance_summary:
            provenance_summary[d.source_name] = {
                "publisher": d.publisher,
                "licence": d.licence,
                "source_version": d.source_version,
                "source_file": d.source_file,
                "source_sha256": d.source_sha256,
                "retrieved_at": d.retrieved_at,
            }

    results = {
        "experiment": "phase4_nlp_threat_intelligence",
        "seed": args.seed,
        "total_documents": len(docs),
        "source_counts": source_counts,
        "doc_type_counts": doc_type_counts,
        "provenance": provenance_summary,
        "entity_extraction_totals": dict(total_ents),
        "uncertain_entity_mentions_flagged": uncertain_total,
        "top_vulnerability_types": dict(vuln_type_freq.most_common(10)),
        "top_platforms": dict(platform_freq.most_common(10)),
        "top_products_canonical": dict(product_freq.most_common(10)),
        "classification_eval": cls_eval,
        "entity_extraction_eval": ner_eval,
        "similarity_samples": similarity_samples,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    args.results_json.parent.mkdir(parents=True, exist_ok=True)
    args.results_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "total_documents": len(docs),
        "doc_type_counts": doc_type_counts,
        "nb_macro_f1": cls_eval["models"]["multinomial_nb"]["macro_f1"],
        "lr_macro_f1": cls_eval["models"]["logistic_regression"]["macro_f1"],
        "cve_eval": ner_eval["cve_primary_id_eval"],
        "attack_primary_recall": ner_eval["attack_primary_id_recall"],
        "runtime_seconds": results["runtime_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
