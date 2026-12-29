"""Strict schema, citation-resolution, and epistemic validator for reports."""

from __future__ import annotations

import json
import re

from intelligence_engine.evidence_management.schemas import (
    REQUIRED_REPORT_KEYS,
    InvestigationContext,
    InvestigationReport,
)

# Catch fabricated CVEs/ATT&CK IDs written inside prose without backing evidence.
_PROSE_ID_RE = re.compile(r"\b(?:CVE-\d{4}-\d{4,7}|T\d{4}(?:\.\d{3})?|M\d{4})\b", re.IGNORECASE)


def validate_and_ground_report(
    raw_json_text: str,
    context: InvestigationContext,
    *,
    generator_mode: str,
    is_llm_generated: bool,
) -> InvestigationReport:
    """Parse JSON report, verify every citation, reject unsupported IDs, and enforce safety."""
    parsed = json.loads(raw_json_text)
    if not isinstance(parsed, dict):
        raise ValueError("Report output must be a JSON object.")

    missing_keys = [k for k in REQUIRED_REPORT_KEYS if k not in parsed]
    if missing_keys:
        raise ValueError(f"Report JSON missing required keys: {missing_keys}")

    valid_map = context.valid_citation_ids()
    validation_warnings: list[str] = []

    raw_cited = [str(x) for x in (parsed.get("cited_ids") or [])]
    resolved_citations: dict[str, str] = {}
    rejected_citations: list[str] = []
    for cid in raw_cited:
        if cid in valid_map:
            resolved_citations[cid] = valid_map[cid]
        else:
            rejected_citations.append(cid)

    if rejected_citations:
        validation_warnings.append(
            f"Removed {len(rejected_citations)} unresolvable/hallucinated citation(s): {rejected_citations}"
        )

    # Check whether summary/hypotheses/facts mention any CVE/ATT&CK/M ID absent from context.
    context_text_blob = json.dumps(context.to_dict()).upper()
    prose_blob = " ".join(
        [
            str(parsed.get("summary", "")),
            " ".join(str(x) for x in (parsed.get("hypotheses") or [])),
            str(parsed.get("potential_impact", "")),
        ]
    )
    unbacked_ids = sorted(
        {
            m.group(0).upper()
            for m in _PROSE_ID_RE.finditer(prose_blob)
            if m.group(0).upper() not in context_text_blob
        }
    )
    if unbacked_ids:
        validation_warnings.append(
            f"Prose referenced identifier(s) not present in supplied evidence: {unbacked_ids}"
        )

    # Enforce human-in-the-loop rule: automation NEVER declares a confirmed attack!
    confirmed_attack = False
    if bool(parsed.get("confirmed_attack", False)):
        validation_warnings.append(
            "Overrode confirmed_attack=true -> false: automated reports cannot confirm attacks without analyst review."
        )

    # Enforce abstention when exact IDs are missing or no evidence exists.
    insufficient = bool(parsed.get("insufficient_evidence", False))
    missing_evidence = [str(x) for x in (parsed.get("missing_evidence") or [])]
    if context.insufficient_exact_evidence:
        insufficient = True
        msg = f"Requested exact identifier(s) not found in corpus: {context.unmatched_exact_ids}"
        if msg not in missing_evidence:
            missing_evidence.append(msg)
    if not context.retrieved_evidence:
        insufficient = True
        msg = "Zero retrieved threat-intelligence passages supplied."
        if msg not in missing_evidence:
            missing_evidence.append(msg)
    if context.prompt_injection_flags:
        validation_warnings.append(
            f"Detected {len(context.prompt_injection_flags)} potential prompt-injection pattern(s) inside untrusted evidence."
        )

    # Filter retrieved_facts entries whose source_id cannot be verified in valid_map.
    clean_facts: list[dict[str, object]] = []
    for fact in parsed.get("retrieved_facts") or []:
        if not isinstance(fact, dict):
            continue
        sid = str(fact.get("source_id", ""))
        if sid in valid_map:
            clean_facts.append(fact)
        else:
            rejected_citations.append(sid)
            validation_warnings.append(f"Dropped retrieved_fact with unverified source_id '{sid}'.")

    return InvestigationReport(
        investigation_id=context.investigation_id,
        context_hash=context.context_hash(),
        generator_mode=generator_mode,
        is_llm_generated=is_llm_generated,
        summary=str(parsed.get("summary", "")),
        observations=[str(x) for x in (parsed.get("observations") or [])],
        model_predictions=[str(x) for x in (parsed.get("model_predictions") or [])],
        retrieved_facts=clean_facts,
        hypotheses=[str(x) for x in (parsed.get("hypotheses") or [])],
        potential_impact=str(parsed.get("potential_impact", "")),
        recommended_defensive_steps=[str(x) for x in (parsed.get("recommended_defensive_steps") or [])],
        missing_evidence=missing_evidence,
        insufficient_evidence=insufficient,
        confirmed_attack=confirmed_attack,
        cited_ids=sorted(resolved_citations.keys()),
        resolved_citations=resolved_citations,
        rejected_citations=sorted(set(rejected_citations)),
        prompt_injection_warnings=list(context.prompt_injection_flags),
        validation_warnings=validation_warnings,
    )
