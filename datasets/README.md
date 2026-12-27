# `datasets/` — Network Telemetry & Threat Intelligence Corpora

- **Status:** Phase 1 complete — **all 8 CIC-IDS2017 CSVs downloaded, verified & preprocessed** (`2,830,743` raw → `2,522,362` clean rows)
- **Local target path (gitignored):** `datasets/raw/cicids2017/MachineLearningCVE/`
- **Processed outputs (gitignored):** `datasets/processed/cicids2017/cicids2017_featured.csv`, `datasets/processed/cicids2017/eda_summary.json`, `datasets/splits/cicids2017_split_manifest.json`
- **Verify command:** `python3 -m ml_engine.preprocessing.run_pipeline --mode verify`
- **EDA & checksums:** See [`../docs/01_DATA_AND_PREPROCESSING/EDA_REPORT.md`](../docs/01_DATA_AND_PREPROCESSING/EDA_REPORT.md) and [`../docs/01_DATA_AND_PREPROCESSING/DATASET_CARD.md`](../docs/01_DATA_AND_PREPROCESSING/DATASET_CARD.md)

## Candidate Network Datasets (Start with One)

1. **CIC-IDS2017** — Initial intrusion detection experiments and label inspection
2. **CSE-CIC-IDS2018** — Broader intrusion detection scenarios (secondary evaluation)
3. **UNSW-NB15** — Independent cross-dataset evaluation
4. **NSL-KDD** — Optional foundational benchmark only (not representative of modern traffic)

## Threat Intelligence Sources

- MITRE ATT&CK (`https://attack.mitre.org/`)
- NVD (`https://nvd.nist.gov/`)
- CISA Known Exploited Vulnerabilities Catalog (`https://www.cisa.gov/known-exploited-vulnerabilities-catalog`)
- CVE Program (`https://www.cve.org/`)

## Guardrails

- Keep raw data immutable and track provenance, URLs, retrieval timestamps, licences, and versions.
- Do not commit large raw datasets or sensitive/personal data into Git.
- Do not blindly merge datasets with different schemas or label taxonomies.
