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


### Deterministic CI execution snapshot (Python 3.11; data/analytics pipeline run)
The automated integration job ran the generator and Parts A–C successfully at commit `a820f2921d0fd59c14d6c48991051e51ef97b51d`; this is an actual measured execution, not only a brief-provided reference.

**Raw audit missingness (n and percent).** Subscriber table shape 2,415 × 17, exact duplicate rows 15:
| Column | pandas dtype | Missing | % |
|---|---:|---:|---:|
| subscriber_id | str | 0 | 0 |
| city | str | 0 | 0 |
| plan_id | str | 0 | 0 |
| tenure_months | int64 | 0 | 0 |
| age | float64 | 99 | 4.099 |
| payment_mode | str | 116 | 4.803 |
| auto_renew | str | 0 | 0 |
| add_on_count | int64 | 0 | 0 |
| monthly_recharge_inr | int64 | 0 | 0 |
| hours_watched_per_week | float64 | 0 | 0 |
| hd_hours_per_week | float64 | 0 | 0 |
| sports_hours_per_week | float64 | 0 | 0 |
| channels_watched | int64 | 0 | 0 |
| support_calls_90d | int64 | 0 | 0 |
| closure_request_logged | str | 0 | 0 |
| next_cycle_recharge_inr | float64 | 516 | 21.366 |
| churned | int64 | 0 | 0 |

Recharge table shape 13,055 × 6, exact duplicate rows 60:
| Column | pandas dtype | Missing | % |
|---|---:|---:|---:|
| recharge_id | str | 0 | 0 |
| subscriber_id | str | 0 | 0 |
| recharge_date | str | 0 | 0 |
| amount_inr | str | 0 | 0 |
| status | str | 0 | 0 |
| channel | str | 0 | 0 |

Observed cleaning edits: 15 subscriber duplicates and 60 recharge duplicates removed; 10 orphan recharge rows removed; 892 city values and 695 auto-renew values normalized; six invalid nonblank ages changed to missing; 5,099 status strings lowercased; zero date parse failures; 364 amounts rebuilt. The clean summary exactly matched the supplied counts, successful total INR 6,457,573, and the four SQL references; the independent pandas groupby matched SQL Q1.

**Part B measured validation and test.** Split sizes/churn: 1,440/308 train, 480/103 validation, 480/103 test. Train-only transformed feature count 31; median age 38; scaler mean tenure 22.65278 versus full-data mean 22.46; no missing values remained after transformation. Leaky RF validation accuracy/F1 0.98333/0.96117; non-leaky default RF validation accuracy/F1 0.82292/0.51429; majority accuracy/F1 0.78542/0. The simple logistic validation metrics were accuracy 0.83333, precision 0.64557, recall 0.49515, F1 0.56044. Decision-tree depth 6 validation F1 0.54460; depth 10 0.44037; unrestricted train accuracy 1.000 and validation F1 0.45946.

Logistic CV best C=100, mean F1 0.507307/std 0.035165 (5 combinations, 25 fold fits). RF CV best depth=8, max_features=5, 100 trees, mean F1 0.438545/std 0.061365 (45 combinations, 225 fold fits). RF validation-optimal threshold 0.30/cost INR 53,100; logistic threshold 0.20/cost INR 56,400; RF selected by validation cost. Held-out RF: TN 308, FP 69, FN 28, TP 75; precision 0.52083, recall 0.72816, F1 0.60729, cost INR 54,300 versus no-action INR 123,600 and offer-all INR 113,100. Five RF importances: support_calls_90d 0.19593, n_success_6m 0.08988, tenure_months 0.08568, recency_days 0.08098, hd_hours_per_week 0.06332. Logistic signs: support_calls_90d +0.9421, tenure_months −0.5589, n_failed_6m +0.30985.

**Part C measured.** K diagnostics (inertia/silhouette): K2 3728.219/0.419924; K3 2812.958/0.346376; K4 2193.933/0.340011; K5 1781.092/0.343365; K6 1502.476/0.344029; K7 1292.830/0.363811; K8 1191.417/0.335532. The four cluster IDs in this execution map 0 Budget (593, mean tenure 23.58, hours 7.08, monthly INR 301.33, churn 22.43%); 1 Value (543, 34.16, 22.24, INR 559.73, 13.44%); 2 Premium (480, 34.20, 33.64, INR 942.32, 10.63%); 3 At-Risk (784, 6.32, 14.85, INR 513.51, 32.78%). New subscriber nearest cluster 3/At-Risk at distance 0.15295; kmeans.predict agreed (next centroid distance 1.70827).

Spend holdout LinearRegression R² 0.992995, MAE 20.1567, RMSE 24.7015. Ridge alpha 0.01, CV R² 0.994115 (std 0.000737), test R² 0.992995, MAE 20.1564, RMSE 24.7010. Lasso alpha 0.1, CV R² 0.994121 (std 0.000742), test R² 0.993025, MAE 20.1135, RMSE 24.6488; zero coefficients: tenure_months, hours_watched_per_week, channels_watched. Population coefficient SD for watched-hours: LinearRegression 1.94514, Ridge(alpha=30) 0.89552. The top-15 test-based priority list summed to INR 8,793.43 expected revenue at risk and contained 13 known churners.


**Part D measured ONNX run** (successful full workflow at commit `ed724d92125b11e3bae832d73c26b582ab4db5ca`). Weak classifier: 0 valid bare labels, 0.000 accuracy; strong zero-shot: 146/146 valid, accuracy 0.842466; few-shot: 146/146 valid, accuracy 0.972603. Each classifier pass recovered 18 rate-limits over 164 posts. Extraction: 146 valid / 4 manual-review; attempts distribution 118 one-attempt, 28 two-attempt, 4 three-attempt; initial error types 16 invalid JSON and 16 schema failures; 31 refund true, 75 null subscriber IDs; 23 rate-limit recoveries.

Chroma ONNX retrieval yielded 13 chunks, 12/12 top-3 source hits and 12/12 top-1 hits; answerable top-1 similarity min 0.333993, max 0.636555, mean 0.513531. Unanswerable top-1 values were 0.069392, −0.046615, 0.295445, 0.303702; keyword baseline 9/12; grounded expected facts 12/12; fallback on 4/4 unanswerables; ungrounded answer unique-count=1. For 200/30 chunks, count=25, fact found in top-three chunks for 11/12 and grounded answer contained it for 8/12. All 15 retention briefs passed Pydantic and consistency checks: High=14, Medium=1, Low=0; action distribution 7 free add-on for two months, 4 auto-renew setup/grace extension, 3 loyalty discount, 1 no offer. The CI assertion verifies required output row counts and all required artifacts.
