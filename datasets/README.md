# `datasets/` — Network Telemetry & Threat Intelligence Corpora

- **Status:** Not started (Planned for **Phases 1, 4, 6**)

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
