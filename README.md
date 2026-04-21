# IDC6940: Capstone Course in Data Science

Project by: Rishav
MS Data Science & Artificial Intelligence​
Computational Data Analytics

This project replicates and extends Florackis et al. (2023, *Review of Financial Studies* 36:351-407) by constructing a cybersecurity disclosure similarity measure from 10-K Item 1A text and evaluating its behavior around the December 2023 SEC cybersecurity disclosure rule.

## Project Scope

- Corpus: 8,328 10-K filings, 567 firms, 2010-2026.
- Final usable extraction corpus: 6,170 firm-years (74.1%).
- Primary measure: cosine similarity cybersecurity risk score (not binary breach classification).
- Novel contribution: pre/post SEC Dec 2023 policy break analysis with 8-K validation context.

## Data Status

- Audit Analytics Cybersecurity: 1,387 breach records (2004-2025).
- Compustat Annual: 85,007 rows.
- CRSP Monthly v2: 767,463 rows.
- CRSP/Compustat merged (`ccmmsffunda`): 510,140 rows, fiscal years 2013-2025.
- SEC 8-K dataset: 26,943 filings (2022-2026), including sparse Item 1.05 adoption (19 filings).

## Pipeline Status

Pipeline status is **v1 complete** (2026-04-18). Core scripts are implemented and results are final; remaining work is paper writing and robustness framing.

Completed stages:

1. Training sample build.
2. Cosine similarity index.
3. Financial data merge.
4. SEC rule pre/post analysis.
5. Florackis Table 6 replication.
6. FinBERT robustness similarity index.
7. Breach prediction ML benchmark.

## Main Empirical Findings

- Post-2021 sign flip in TF-IDF-based breach premium persists after leave-one-out contamination correction.
- SEC rule effect is best framed as **trend acceleration**, not a clean regression discontinuity level break.
- Replication regressions show a **negative** cs_score coefficient on future breach (sign reversal vs. Florackis), interpreted as a substantive finding, not a pipeline bug.
- FinBERT robustness indicates TF-IDF and semantic similarity diverge materially; TF-IDF sign flip does not carry over to BERT.
- ML breach prediction remains near-random across models and feature sets, reinforcing the negative-result interpretation.

## Key Paths

- Final extracted Item 1A text: `data/extracted_item1a_final/`
- Extraction summary: `data/item1a_extraction_final_summary.csv`
- Primary cosine index: `data/outputs/cybersecurity_risk_index.csv`
- Merged panel: `data/outputs/panel_merged.csv`
- SEC 8-K summary: `data/outputs/sec_8k_summary.csv`
- Replication output: `data/outputs/replication_table6.csv`
- BERT outputs: `data/outputs/cybersecurity_risk_index_bert.csv`
- ML benchmark output: `data/outputs/breach_prediction_results.csv`

## Code Conventions

- Scripts live under `src/`.
- Outputs live under `data/outputs/`.
- External raw data lives under `data/external/`.
- Scripts use pandas/numpy/scikit-learn/scipy and include a `main()` entrypoint plus `if __name__ == '__main__':`.
