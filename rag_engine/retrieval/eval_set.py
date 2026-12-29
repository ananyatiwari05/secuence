"""Manually curated, corpus-verified RAG evaluation set (Phase 6 & Phase 7 shared).

Contains 18 queries spanning:
- paraphrased_attack (6): conceptual wording matching CIC-IDS2017 threat families
- exact_id (6): exact CVE / ATT&CK / Mitigation identifiers (tests lexical vs dense!)
- defensive_mitigation (4): defensive hardening & control lookup
- negative_out_of_scope (2): unanswerable queries verifying low-confidence / abstention
"""

from __future__ import annotations

from rag_engine.retrieval.dense_retriever import EvalQuery

CURATED_RAG_EVAL_SET: tuple[EvalQuery, ...] = (
    # --- Paraphrased / Conceptual Attack Queries (semantic retrieval sweet spot) ---
    EvalQuery(
        query_id="para_01",
        category="paraphrased_attack",
        query="scanning open network ports on remote hosts to discover listening services",
        expected_parent_ids=("mitre_attack:T1046",),
        notes="Previously missed in Phase 4 TF-IDF baseline due to 350-technique cap & wording gap.",
    ),
    EvalQuery(
        query_id="para_02",
        category="paraphrased_attack",
        query="distributed volumetric traffic flood overwhelming network bandwidth availability",
        expected_parent_ids=("mitre_attack:T1498", "mitre_attack:T1498.001"),
    ),
    EvalQuery(
        query_id="para_03",
        category="paraphrased_attack",
        query="repeatedly guessing passwords against remote login services like SSH or FTP",
        expected_parent_ids=("mitre_attack:T1110", "mitre_attack:T1110.001"),
    ),
    EvalQuery(
        query_id="para_04",
        category="paraphrased_attack",
        query="sending HTTP requests that exhaust application server memory or CPU",
        expected_parent_ids=("mitre_attack:T1499.003", "mitre_attack:T1499"),
    ),
    EvalQuery(
        query_id="para_05",
        category="paraphrased_attack",
        query="exploiting software bug in internet-facing web application for initial foothold",
        expected_parent_ids=("mitre_attack:T1190",),
    ),
    EvalQuery(
        query_id="para_06",
        category="paraphrased_attack",
        query="botnet command and control communication hidden inside standard web protocols",
        expected_parent_ids=("mitre_attack:T1071", "mitre_attack:T1071.001"),
    ),
    # --- Exact Technical Identifier Queries (dense-only weakness; BM25 shines in Phase 7!) ---
    EvalQuery(
        query_id="exact_01",
        category="exact_id",
        query="CVE-2026-156442",
        expected_parent_ids=("cisa_kev:CVE-2026-156442",),
    ),
    EvalQuery(
        query_id="exact_02",
        category="exact_id",
        query="CVE-2026-125615",
        expected_parent_ids=("cisa_kev:CVE-2026-125615",),
    ),
    EvalQuery(
        query_id="exact_03",
        category="exact_id",
        query="CVE-1999-1065",
        expected_parent_ids=("nvd:CVE-1999-1065",),
    ),
    EvalQuery(
        query_id="exact_04",
        category="exact_id",
        query="T1498.001",
        expected_parent_ids=("mitre_attack:T1498.001",),
    ),
    EvalQuery(
        query_id="exact_05",
        category="exact_id",
        query="T1046",
        expected_parent_ids=("mitre_attack:T1046",),
    ),
    EvalQuery(
        query_id="exact_06",
        category="exact_id",
        query="M1037",
        expected_parent_ids=("mitre_mitigation:M1037",),
    ),
    # --- Defensive Mitigation Queries ---
    EvalQuery(
        query_id="mit_01",
        category="defensive_mitigation",
        query="filter malicious network traffic at firewall boundaries to block attacks",
        expected_parent_ids=("mitre_mitigation:M1037",),
        doc_types_filter=("attack_mitigation",),
    ),
    EvalQuery(
        query_id="mit_02",
        category="defensive_mitigation",
        query="segment internal networks to restrict lateral movement and isolate hosts",
        expected_parent_ids=("mitre_mitigation:M1030",),
        doc_types_filter=("attack_mitigation",),
    ),
    EvalQuery(
        query_id="mit_03",
        category="defensive_mitigation",
        query="enforce lockout policies and password complexity against guessing attacks",
        expected_parent_ids=("mitre_mitigation:M1036",),
        doc_types_filter=("attack_mitigation",),
    ),
    EvalQuery(
        query_id="mit_04",
        category="defensive_mitigation",
        query="SQL injection vulnerability in Quantum CatDV Server required remediation",
        expected_parent_ids=("cisa_kev:CVE-2026-156442",),
    ),
    # --- Out-of-scope / Negative Controls (verify abstention / low score awareness) ---
    EvalQuery(
        query_id="neg_01",
        category="negative_out_of_scope",
        query="CVE-2099-9999999 quantum microwave oven overflow",
        expected_parent_ids=(),
        notes="Non-existent CVE; system must NOT pretend this CVE is documented.",
    ),
    EvalQuery(
        query_id="neg_02",
        category="negative_out_of_scope",
        query="recipe for baking sourdough bread with rosemary",
        expected_parent_ids=(),
        notes="Completely unrelated domain query.",
    ),
)
