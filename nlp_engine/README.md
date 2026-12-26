# `nlp_engine/` — NLP Threat Intelligence Processing

- **Status:** Not started (Planned for **Phase 4**)
- **Primary Stack:** spaCy, Scikit-learn (TF-IDF baselines), Hugging Face Transformers, Sentence Transformers, PyTorch
- **Blueprint Mapping:** Component D (NLP Threat Intelligence Processing)

## Submodules

- `preprocessing/` — Cleaning, parsing, and raw-source reference preservation
- `document_classification/` — Advisories, vulnerability disclosures, malware analysis, phishing reports, etc. (start with TF-IDF baselines before transformers)
- `entity_extraction/` — NER for CVE IDs, products, platforms, vulnerability types, and ATT&CK techniques
- `semantic_analysis/` — Entity normalisation/canonicalisation and semantic similarity across documents

## Guardrails

- Preserve metadata: title, publisher, publication/update dates, references, affected products, source URL, retrieval timestamp, version.
- Evaluate extraction quality against a manually checked sample; do not infer relationships absent from the source text.
