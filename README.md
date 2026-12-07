# Subscriber Retention & Support Copilot

## Overview
A reproducible capstone-style analytics and support workflow over deterministic **synthetic** subscriber records. Tata Play is scenario framing only: no actual Tata Play subscriber information, policies or prices are represented. All monetary figures are INR. The four stages are data-quality/SQLite, churn prediction, segmentation + spend prediction, and support-ticket/policy copilot.

Repository modules:
- `generate_data.py`, `mock_llm.py`: supplied deterministic source files (preserved verbatim).
- `part_a.py`, `sql/queries.sql`: audit, cleaning, SQLite and analytical SQL.
- `features.py`, `part_b.py`: shared six-month feature engineering, train/validation/test workflow and model evaluation.
- `part_c.py`: K-means diagnostics, Ridge/Lasso spend modelling and revenue-at-risk ranking.
- `llm_client.py`, `copilot.py`: offline mock API client, ticket classification/extraction, Chroma retrieval and Pydantic retention briefs.

## Reproduce
Python 3.11 or 3.12 is recommended. SQLite >=3.25 is required. A first Chroma embedding run downloads the free Chroma ONNX MiniLM model (about 80 MB; internet required once; no account/API key). The supplied mock LLM is offline.

1. `python -m venv .venv`
2. Activate the environment: Windows `.venv\\Scripts\\activate`; macOS/Linux `source .venv/bin/activate`.
3. `python -m pip install --upgrade pip`
4. `python -m pip install -r requirements.txt`
5. `python generate_data.py`
6. `python demo_client.py`
7. `python part_a.py`
8. `python part_b.py`
9. `python part_c.py`
10. `python copilot.py`

The scripts are sequential: A creates cleaned CSVs and SQLite; B creates the fitted classifier and 480 held-out scores; C consumes those scores and writes segments plus the top-15 list; D consumes the prior artifacts and writes ticket, retrieval and brief outputs. Generated reports are emitted under `outputs/part_a_report.json`, `outputs/part_b_report.json`, `outputs/part_c_report.json` and `outputs/part_d_report.json`. The individual mandated CSV/JSONL files are also written there. Re-running the generator resets the deterministic synthetic raw data.

For the optional live client only, set `LLM_MODE=live`, `OPENROUTER_API_KEY` and optionally `LLM_URL` in the environment. No key is embedded in source. Do not use live mode for grading; mock mode is the default.

## Part A
The raw generator's terminal checkpoint is `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. Audit details include shape, dtypes, missing counts and percentages for every source column. The cleanup deduplicates exact rows, maps city spellings/case to the seven required canonical cities, maps auto-renew Y/N variants to Yes/No, sets ages outside 10–100 to missing, removes orphan recharge subscribers, lowercases statuses, parses amounts and rebuilds unparseable amounts from the matched subscriber's monthly recharge. Dates are parsed and plans are copied unchanged. **No missing values are imputed in Part A**; missingness is retained for the training-only imputation pipeline in Part B.

Reference checkpoints supplied with the project brief (compare against the generated report): 2,415 subscriber rows with 15 exact duplicates and 2,400 unique subscriber IDs; 99 blank ages before cleaning, six ages outside 10–100, 116 blank payment modes, 516 blank next-cycle targets. Raw recharges: 13,055 rows, 60 exact duplicates, 12,995 distinct recharge IDs, 366 non-plain numeric amounts and 10 orphan subscriber IDs. Expected cleaned totals are 2,400 subscribers, 12,985 recharges, 364 amount repairs; statuses success 11,442 / failed 1,422 / pending 121; successful recharge sum INR 6,457,573. Q1–Q4 SQL results and city/plan summaries are recorded in the generated Part A JSON/CSV report.

SQL Q1 is successful recharge revenue/mean/distinct subscriber count by plan. Q2 uses LEFT JOIN to expose subscribers with no successful recharge (reference: 76; 68 at zero tenure); an INNER JOIN would eliminate precisely these unmatched subscribers. Q3 compares RANK, DENSE_RANK and ROW_NUMBER by city, with subscriber ID as deterministic ROW_NUMBER tie-breaker. Use ROW_NUMBER for a single top spender per city; RANK and DENSE_RANK deliberately preserve tied top positions and therefore return multiple rows. Q4 calculates the ordered successful-recharge running total for TP00010.

## Part B
Target is categorical `churned` (514/2,400 = 21.42%), to drive proactive retention outreach. A false negative is costed at INR 1,200 and a needless retention offer at INR 300. The feature table has 12 numeric and four categorical predictors; closure_request_logged and next_cycle_recharge_inr are post-outcome leakage and excluded from production predictors. Recharge-derived features are cut off at 2026-03-31.

The split is stratified with seed 42: hold out 20% test first (480 rows, 103 churners); split the remaining 1,920 into 1,440 training (308 churners) and 480 validation (103 churners). Training fits preprocessing and model; validation is used for model/grid/threshold selection; test is touched once for final reporting. Median imputation, scaling and most-frequent categorical imputation/one-hot encoding live in a train-fitted ColumnTransformer. No imputer, scaler or encoder sees validation/test during fit, and threshold choice uses validation probabilities only.

The report JSON contains the deliberately leaky validation experiment, majority baseline, logistic/tree/RF diagnostics, tree-depth sweep, 5-fold stratified CV grids (5 logistic combinations and 45 RF combinations; 225 RF fits), validation cost curves, threshold, selected-model test confusion counts/precision/recall/F1/cost, feature importance, and reload-prediction check. Model choice is by minimum validation cost; the selected fitted pipeline is persisted to `outputs/churn_model.joblib`. The test scores are `subscriber_id,churn_probability,churned`.

Project-brief reference checkpoints: majority baseline accuracy 0.785 and churn F1 0; LogisticRegression validation accuracy/precision/recall/F1 approximately 0.833/0.646/0.495/0.560; expected train-only preprocessing output 31 columns, median age 38, training scaler tenure mean 22.65 (full data mean 22.46). Leakage experiment with the two forbidden columns is approximately accuracy 0.983/F1 0.961 versus non-leaky RF approximately 0.82/F1 0.51. These are reference expectations, not asserted local measurements; inspect `outputs/part_b_report.json` for your exact environment run.

## Part C
K-means is fitted to exactly tenure_months, hours_watched_per_week and monthly_recharge_inr after StandardScaler, using K=2..8, n_init=10 and seed 42; the current selection is K=4 and segment IDs remain arbitrary labels. Segment profile uses size, mean tenure, mean weekly hours, mean recharge and churn rate only to describe/name clusters. A hand-calculated nearest-centroid check for the synthetic new subscriber (4 months, 15 hours/week, INR 520/month) is asserted against `predict`.

The spend target is next_cycle_recharge_inr for non-churned subscribers only. The script compares LinearRegression, grid-tuned Ridge and Lasso, reports test R²/MAE/RMSE and selected alpha, records zero Lasso coefficients and runs the five-seed coefficient-stability experiment (population standard deviation). The best Ridge is refit on observed staying customers and predicts spend for the 480 Part B test IDs. Expected revenue risk is churn probability × predicted next-cycle recharge; the highest 15 are written to `outputs/retention_priority.csv` with the required fields. This priority list is built from held-out test subscribers whose outcomes are already known, so it illustrates the ranking method and is **not** a forward-looking evaluation.

## Part D
`llm_client.py` defaults to `mock_llm.post`; it sends model `openai/gpt-4o-mini`, Bearer auth and JSON content type, retries only HTTP 429 up to three times with exponential delay, and raises on other non-200 statuses. A configuration-only live mode exists, but is not used for reproducibility. The classifier uses LangChain ChatPromptTemplate → callable → StrOutputParser and runs weak, strong zero-shot and 13-example few-shot prompts on the 146 readable tickets. Extraction validates every ticket with Pydantic, retries validation errors twice, and records unresolved cases as `manual_review`.

Policy documents are chunked with 400/60 and embedded by Chroma's built-in ONNXMiniLM_L6_V2 (the approved all-MiniLM-L6-v2 alternative; avoids installing PyTorch); cosine distance is converted to similarity (1-distance). Retrieval returns top three source-attributed chunks. A 0.32 rejection threshold is a conservative reference midpoint; the brief notes the answerable/unanswerable similarity gap is narrow (~0.03), so borderline flips should be reported, not hidden. The evaluation compares grounded and ungrounded responses, keyword file matching, and a 200/30 chunk-size ablation. The brief pipeline reads subscriber/recharge data from SQLite, re-scores the persisted model (asserting probability agreement to four decimals), derives High ≥0.40 / Medium ≥0.20 / Low, retrieves policy context, and validates the generated JSON plus subscriber/risk/source consistency.

Expected reference checkpoints from the supplied brief: 118 ticket records validate first try, 28 after one retry and four unreadable tickets remain manual-review; 146 valid records contain 31 wants_refund=true and 75 null subscriber IDs. Retrieval reference: 12/12 answerable questions hit correct source at top-1 and top-3; keyword baseline 9/12; 4 unanswerables fall back exactly. For 200/30 chunking, the expected count is 25; the correct fact appears in top-3 chunks for 11/12 answerable questions and grounded answers contain it for 8/12 (compared with 12/12 for 400/60). Smaller chunks split relevant policy sentences across boundaries and can omit qualifying conditions or time windows from the retrieved top-three context. Your actual values and action/risk-band counts are in `outputs/part_d_report.json`; reference counts are not substituted for measured values.

## Limitations and Next Steps
- Synthetic generated data has no external validity; fictional policies must not be treated as real company policy.
- One label snapshot cannot establish temporal stability or drift.
- A deterministic mock API tests prompt wiring and validation, not the quality, latency or safety of a production LLM.
- The similarity threshold is calibrated on a narrow separation; evaluate abstention on broader queries and paraphrases.
- The priority output is computed on a known-outcome test sample for demonstration; production ranking must be scored on future/unseen periods.
- Segment IDs are arbitrary and cluster membership can move with package versions or new population data.
- Before production: temporal backtesting, governance/privacy review, bias/fairness analysis, monitoring, offer-cost re-estimation, human approval and a real retrieval/LLM security evaluation.


### Rubric reference checkpoint appendix (provided reference values, not claimed as this environment's measured output)

**Part A.** Successful-recharge Q1 by plan (revenue / mean / distinct subscriber count): Premium 1,471,199 / 860.35 / 339; Standard 1,323,622 / 492.60 / 559; Standard HD 1,283,471 / 645.61 / 407; Premium Plus 1,262,398 / 1,075.30 / 228; Basic 782,554 / 326.61 / 493; Basic Lite 334,329 / 224.83 / 298. Q2 reference: 76 subscribers with no successful recharge, 68 at tenure zero. Q3 reference RANK=1 counts: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4; ROW_NUMBER=1 is exactly one per city. Kolkata top four: TP00074 (6,876; RANK/DENSE_RANK/ROW_NUMBER 1/1/1), TP00917 (6,876; 1/1/2), TP00143 (6,582; 3/2/3), TP01355 (6,582; 3/2/4). Q4 TP00010: five rows; final cumulative total INR 2,490.

**Part B.** Majority accuracy/F1 0.785/0; logistic validation accuracy/precision/recall/F1 0.833/0.646/0.495/0.560; unrestricted decision tree and default RF train accuracy 1.000, validation F1 about 0.46/0.51. Tree depth reference peaks around depth 6 (F1 about 0.545) and falls to about 0.44 at depth 10. Leakage RF reference accuracy/F1 0.983/0.961; no-leak about 0.82/0.51. Logistic CV best C=100, mean F1 0.507/std 0.035; RF CV best depth=8, max_features=5, n_estimators=100, mean F1 0.434/std 0.060. Validation cost reference: RF threshold 0.30, INR 51,900; logistic threshold 0.20, INR 56,400. Reference test RF TN/FP/FN/TP 311/66/29/74, precision 0.529, recall 0.718, F1 0.609, cost INR 54,600; logistic 275/102/17/86, precision 0.457, recall 0.835, F1 0.591, cost INR 51,000. No-action INR 123,600; offer-all INR 113,100.

**Part C.** K-means reference inertia/silhouette: K2 3728.2/0.420; K3 2813.0/0.346; K4 2193.9/0.340; K5 1781.1/0.343; K6 1502.5/0.344; K7 1292.8/0.364; K8 1191.4/0.336. For K=4, approximate sizes 593/543/480/784; the 784 group is the At-Risk group (tenure mean ≈6.3 months, churn ≈33%), the 480 group is Premium (mean recharge ≈INR 942, churn ≈11%). Usage correlation reference pairs above |0.9|: watched-hours/HD 0.979; watched-hours/sports 0.947; watched-hours/channels 0.938; HD/sports 0.927; HD/channels 0.921; sports/channels 0.891 is below cutoff. Ridge/Lasso reference R²≈0.993, MAE≈20, RMSE≈25; best Ridge alpha 0.01, Lasso alpha 0.1; Lasso zeroes tenure_months, hours_watched_per_week, channels_watched; population SD of standardized watched-hours coefficient ≈1.95 for LinearRegression and ≈0.90 for Ridge(alpha=30).

**Part D.** Extraction reference: 118 first-pass valid, 28 valid after one retry, 4 manual review; 32 initial failures split into 16 invalid JSON (12 chatty prose, four unreadable) and 16 schema-invalid JSON (six urgency 7, ten invalid categories); 23 rate-limit recoveries. Among 146 validated records: 31 wants_refund=true, 75 null subscriber_id. Retrieval: answerable top-1 similarity 0.334–0.637 (mean ≈0.51); unanswerable scores 0.069, −0.047, 0.295, 0.304; threshold near 0.32 has only ≈0.03 gap. 12/12 answerable source hits at top-1/top-3; keyword baseline 9/12; 4/4 unanswerable fallbacks; 12/12 expected facts in grounded answers; all 16 ungrounded replies are the same confident mock invention. At chunk size 200/overlap 30, expected 25 chunks, 11/12 expected facts in top-three context and 8/12 grounded answers contain the fact (versus 12/12 at 400/60).


### Interpretation notes
- The K=2 silhouette is strongest in the supplied reference because two broad groups are cleanly separated, but it collapses commercially distinct profiles. K=8 lowers inertia by construction because additional centroids shrink within-cluster distances, yet it fragments the population and does not automatically create useful actions. K=4 is the reference compromise at the elbow: the profile table supports a distinct Premium and At-Risk treatment while retaining understandable group sizes.
- Usage variables are highly collinear: hours watched, HD hours, sports hours and channel count encode overlapping engagement. Lasso can set one redundant coefficient to zero while preserving predictive fit; this is feature selection under correlation, not proof that the discarded behavior is unimportant. Large variation in ordinary least-squares coefficients across subsamples, reduced by Ridge shrinkage, means coefficients should not be interpreted causally or individually when predictors move together.
- The four reference out-of-scope questions have top-1 similarity values 0.069, −0.047, 0.295 and 0.304. The student-discount question is the borderline candidate at about 0.304: “discount” overlaps the retention-offer policy vocabulary, but the retrieved policy provides no student-specific eligibility. Embedding retrieval captures paraphrases (for example top-up/recharge and picture freezing/pixelation) that literal keyword counts can miss; keyword matching is sensitive to surface word choice.
- In the reference validation-cost comparison, the random forest threshold/model costs INR 51,900 versus logistic INR 56,400, so the RF is selected on validation cost. Logistic regression remains easier to explain as a linear weighted score, while the RF can model non-linear combinations and interactions; selection is by the specified asymmetric business cost, not by the test-set metric. The final selected model name, cutoff and held-out score are emitted in the Part B report.
- The Part D client demonstration is expected to return HTTP 401 for missing bearer auth, 404 for the incorrect endpoint, finish_reason `length` for a three-token cap, “I do not know your name.” without prior turn context, “Your name is Asha.” when the earlier turn is included in the same message list, and 33 posts / 3 recovered 429s for 30 logical requests.
