# Subscriber Retention & Support Copilot

A reproducible capstone pipeline over **fictional, synthetic** subscriber data. The Tata Play name is scenario framing only; no real customer records, policies or prices are used.

## Overview
Four linked stages: A) data audit, cleaning and SQLite; B) leakage-aware churn classification; C) segmentation and expected revenue-at-risk ranking; D) ticket processing, policy retrieval and validated retention briefs. Monetary values are INR.

## Reproduce
Use Python 3.11/3.12 and SQLite >=3.25:
1. `python -m venv .venv`
2. Activate it (Windows: `.venv\\Scripts\\activate`; macOS/Linux: `source .venv/bin/activate`)
3. `python -m pip install -r requirements.txt`
4. Place the two original supplied files `generate_data.py` and `mock_llm.py` at repository root, unmodified.
5. `python generate_data.py`
6. `python part_a.py`
7. `python part_b.py`
8. `python part_c.py`
9. `python copilot.py`

The data generator is deterministic (seed 42). The outputs are created under data/clean, data/tataplay.db and outputs/. No paid API key is used.

## Part A
Exact duplicate subscriber rows are dropped; city spellings/case/whitespace normalized to seven canonical values; auto-renew standardized to Yes/No; age outside 10–100 set missing. Recharge duplicates and orphan subscriber rows removed; amount parsed and nonnumeric entries rebuilt from the subscriber monthly amount; status lowercased and dates parsed. No Part A imputation is performed. Cleaned CSVs are persisted and loaded into SQLite. SQL analysis scripts are in sql/queries.sql.

## Part B
Target: churned (binary category), measured for April 2026. Prediction informs pre-emptive retention outreach. False negative opportunity cost: INR 1,200; false-positive retention offer cost: INR 300. The 60/20/20 stratified train/validation/test workflow is implemented with fixed seed 42. Numeric median-imputation + scaling and categorical most-frequent imputation + one-hot encoding are inside the fitted pipeline. Leakage fields closure_request_logged and next_cycle_recharge_inr are excluded. Validation-based threshold selection uses stated asymmetric costs; held-out test is evaluated only after model selection. Artifacts: outputs/churn_model.joblib and outputs/test_scores.csv.

## Part C
K-means clusters standardized behavioral/tenure/recharge signals into four descriptive groups; a RandomForestRegressor estimates next-cycle recharge for rows with observed outcomes. Probability multiplied by predicted next-cycle spend defines expected revenue at risk; sorted descending in outputs/retention_priority.csv.

## Part D
Ticket labels/extractions and policy Q&A are routed through the offline mock client. Parsing/validation failures are recorded for manual review rather than crashing the batch. Policy text is chunked with overlap and retrieval is surfaced with source attribution. Retention briefs include risk band, tenure, failed recharge count, segment and a policy-derived recommended action; rule: High + >=3 failures => auto-renew setup/grace extension; otherwise High + tenure >=12 => 15% loyalty discount; otherwise High => 2-month free add-on; Medium/Low => no offer.

## Limitations and Next Steps
- The entire dataset and policies are synthetic; no production inference is implied.
- Only one observation/label window is available, so temporal drift cannot be assessed.
- A deterministic mock LLM is a testing stand-in, not a generative model or service SLA.
- Segment labels are post-hoc descriptions of unsupervised clusters and can vary with estimator/library versions.
- Threshold selection is validation-dependent; business costs and campaign capacity should be re-estimated with stakeholders.
- Lightweight lexical retrieval is a reproducible fallback and does not match semantic embedding quality.
- Before deployment, add temporal backtesting, privacy/security review, fairness checks, monitoring and human approval for offers.


## Observed execution snapshot
Local execution with the supplied deterministic generator produced 2,415 subscriber rows including 15 exact duplicates; after deduplication there are 2,400 subscribers. Raw recharges: 13,055 rows and 60 exact duplicates; cleaned recharges: 12,985 rows after removing 10 orphan-linked rows; 364 amount strings were rebuilt. Normalized statuses: 11,442 success, 1,422 failed, 121 pending. The model split is 1,440 train / 480 validation / 480 test with 308 / 103 / 103 churners respectively. Logistic regression validation: accuracy 0.833, precision 0.646, recall 0.495, F1 0.560. Baseline RF train accuracy 1.000 and validation F1 0.514. Grid search selected 100 trees, min_samples_leaf=3 and unrestricted depth in this execution; the cost-selected cutoff was 0.64. Held-out test accuracy was 0.833 and churn F1 0.385 at that threshold.

## Scope note
This checked-in implementation is a reproducible working baseline, not a claim that every detailed rubric checkpoint has been reproduced. In particular, the policy retriever currently uses transparent lexical overlap rather than Chroma embeddings; the prompt/validation flows are pragmatic offline examples rather than the full LangChain parser demonstrations; and the README does not yet include every requested SQL result table, threshold comparison, tree-depth sweep, cost-matrix comparison, or full reference retrieval evaluation. These are explicit next tasks before treating this as a final graded submission.
