"""Phase 12 reproducible system performance & lightweight security audit script."""

from __future__ import annotations

import json
import os
import platform
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from intelligence_engine.evidence_management.schemas import (
    EvidenceItem,
    InvestigationContext,
)
from intelligence_engine.report_generation.assistant import InvestigationAssistant
from ml_engine.anomaly_detection.inference import AnomalyInferenceService
from ml_engine.classification.inference import ClassifierInferenceService
from rag_engine.generation.context_builder import build_grounded_context
from rag_engine.retrieval.bm25_retriever import BM25Retriever
from rag_engine.retrieval.eval_set import CURATED_RAG_EVAL_SET


def _secret_scan(root: Path) -> dict[str, object]:
    """Scan project source files for high-confidence leaked credential patterns."""
    patterns = [
        ("openai_sk", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
        ("google_api", re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b")),
        ("github_pat", re.compile(r"\bghp_[A-Za-z0-9]{25,}\b")),
        ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
        ("private_key_hdr", re.compile(r"-----BEGIN (?:RSA |EC )?PRIVATE KEY-----")),
    ]
    scan_dirs = ("backend", "ml_engine", "nlp_engine", "rag_engine", "correlation_engine", "intelligence_engine", "frontend/src", "tests", "docs")
    exts = {".py", ".ts", ".tsx", ".js", ".md", ".json", ".yml", ".yaml", ".toml", ".txt", ".css", ".html"}
    scanned = 0
    findings: list[dict[str, str]] = []
    for d in scan_dirs:
        p = root / d
        if not p.is_dir():
            continue
        for f in p.rglob("*"):
            if not f.is_file() or f.suffix.lower() not in exts:
                continue
            if "node_modules" in f.parts or "__pycache__" in f.parts:
                continue
            if f.name == "db.sqlite3":
                continue
            scanned += 1
            try:
                txt = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for label, pat in patterns:
                if pat.search(txt):
                    findings.append({"file": str(f.relative_to(root)), "pattern": label})
    return {"files_scanned": scanned, "findings": findings, "clean": len(findings) == 0}


def _env_versions() -> dict[str, str]:
    pkgs = ["numpy", "pandas", "sklearn", "xgboost", "shap", "qdrant_client", "sentence_transformers", "torch", "rank_bm25", "networkx", "django", "rest_framework", "httpx"]
    out: dict[str, str] = {"python": platform.python_version()}
    for name in pkgs:
        try:
            mod = __import__(name)
            out[name] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            out[name] = "missing"
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent

    # 1. Load real 10,000-row CIC-IDS2017 slice for inference throughput measurement.
    t_load0 = time.perf_counter()
    sample_df = pd.read_csv(root / "datasets/processed/cicids2017/cicids2017_featured.csv", nrows=10_000, low_memory=False)
    load_sec = time.perf_counter() - t_load0

    # 2. Phase 2 Isolation Forest inference latency (10,000 rows).
    anom_svc = AnomalyInferenceService(root / "experiments/models/anomaly_phase2/isolation_forest")
    _ = anom_svc.score_dataframe(sample_df.iloc[:100])  # warmup
    t0 = time.perf_counter()
    anom_svc.score_dataframe(sample_df)
    anom_sec = time.perf_counter() - t0

    # 3. Phase 3 XGBoost inference latency (10,000 rows).
    clf_svc = ClassifierInferenceService(root / "experiments/models/classifier_phase3/xgboost_balanced")
    _ = clf_svc.predict_dataframe(sample_df.iloc[:100])  # warmup
    t0 = time.perf_counter()
    clf_svc.predict_dataframe(sample_df)
    clf_sec = time.perf_counter() - t0

    # 4. BM25 retrieval latency across all 18 curated queries.
    chunks_path = root / "datasets/threat_intel/processed/chunks.jsonl"
    with chunks_path.open("r", encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh if line.strip()]
    t_bm0 = time.perf_counter()
    bm25 = BM25Retriever(chunks)
    bm25_build_sec = time.perf_counter() - t_bm0

    bm25_lats = []
    for q in CURATED_RAG_EVAL_SET:
        _, lat_ms = bm25.retrieve(q.query, top_k=10)
        bm25_lats.append(lat_ms)

    # 5. Investigation report synthesis + citation validation latency (20 runs).
    assistant = InvestigationAssistant(llm_adapter=None)
    rep_lats = []
    for q in CURATED_RAG_EVAL_SET:
        hits, _ = bm25.retrieve(q.query, top_k=5)
        ctx_rag = build_grounded_context(q.query, hits, max_tokens=700)
        inv_ctx = InvestigationContext(
            investigation_id=f"bench_{q.query_id}",
            analyst_question=q.query,
            observations=[],
            model_outputs=[],
            graph_context=None,
            retrieved_evidence=[
                EvidenceItem(
                    source_id=str(c["chunk_id"]),
                    parent_document_id=str(c["parent_document_id"]),
                    doc_type=str(c["doc_type"]),
                    title=str(c["title"]),
                    source_name=str(c["source_name"]),
                    source_url=str(c["source_url"]),
                    excerpt=str(c["text"]),
                    retrieval_score=float(c["score"]),
                )
                for c in ctx_rag["selected_chunks"]
            ],
            requested_exact_ids=list(ctx_rag["requested_exact_ids"]),
            unmatched_exact_ids=list(ctx_rag["unmatched_exact_ids"]),
            insufficient_exact_evidence=bool(ctx_rag["insufficient_exact_evidence"]),
        )
        t_r = time.perf_counter()
        assistant.investigate(inv_ctx)
        rep_lats.append((time.perf_counter() - t_r) * 1000.0)

    # 6. Secret scan.
    sec_scan = _secret_scan(root)

    # 7. Hardware & peak RSS (macOS ru_maxrss is in bytes).
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss_bytes / (1024 * 1024) if sys.platform == "darwin" else rss_bytes / 1024.0

    # Aggregate summary metrics from Phases 2, 3, 4, 7, 8, 9 JSON artifacts.
    payload = {
        "experiment": "phase12_system_benchmarks_and_security_audit",
        "environment": {
            "os": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "peak_rss_mb": round(rss_mb, 1),
            "packages": _env_versions(),
        },
        "performance": {
            "csv_read_10k_rows_seconds": round(load_sec, 3),
            "csv_read_rows_per_second": round(10_000 / max(load_sec, 1e-6), 1),
            "isolation_forest_10k_seconds": round(anom_sec, 3),
            "isolation_forest_rows_per_second": round(10_000 / max(anom_sec, 1e-6), 1),
            "xgboost_10k_seconds": round(clf_sec, 3),
            "xgboost_rows_per_second": round(10_000 / max(clf_sec, 1e-6), 1),
            "bm25_index_build_1748_chunks_seconds": round(bm25_build_sec, 3),
            "bm25_query_latency_ms": {
                "mean": round(float(np.mean(bm25_lats)), 2),
                "p95": round(float(np.percentile(bm25_lats, 95)), 2),
                "max": round(float(np.max(bm25_lats)), 2),
            },
            "deterministic_report_gen_latency_ms": {
                "mean": round(float(np.mean(rep_lats)), 2),
                "p95": round(float(np.percentile(rep_lats, 95)), 2),
                "max": round(float(np.max(rep_lats)), 2),
            },
        },
        "security_checks": {
            "secret_scan": sec_scan,
            "note_django_deploy_check": "Run separately via python3 backend/manage.py check --deploy",
        },
    }
    out = root / "experiments/phase12_system_results.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
