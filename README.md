# Overview

An offline, reproducible data science and generative AI capstone for **Tata Play Subscriber Retention & Support Copilot**. The pipeline audits and cleans raw subscriber and recharge exports into a normalized SQLite database (`data/tataplay.db`), trains a leakage-free churn classifier (`outputs/churn_model.joblib`) calibrated to asymmetric retention costs, segments subscribers via K-Means and forecasts next-cycle spend via regularized regression to prioritize revenue at risk (`outputs/retention_priority.csv`), and powers an offline LangChain + Pydantic + ChromaDB support copilot for ticket triage, structured extraction, grounded policy QA, and retention action briefs (`outputs/retention_briefs.jsonl`).

# Reproduce

1. `python -m venv venv`
2. `source venv/bin/activate`  *(Windows: `venv\Scripts\activate`)*
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python part_a.py`
6. `python part_b.py`
7. `python part_c.py`
8. `python llm_client.py`
9. `python part_d_tickets_rag.py`
10. `python copilot.py`

*(Note: Setting `LLM_MODE=live` and `OPENROUTER_API_KEY=<key>` switches `llm_client.py` from `mock_llm.post` to a live OpenRouter endpoint without code changes.)*

# Part A

### Raw Data Audit
* **Subscribers (`data/raw/subscribers.csv`):** 2,415 rows $\times$ 17 columns; 15 exact duplicate rows; 2,400 distinct `subscriber_id`s.
  * Missing values: `age` 99 (4.10%), `payment_mode` 116 (4.80%), `next_cycle_recharge_inr` 516 (21.37%); all other columns 0%.
  * Data quality issues: 6 impossible `age` values outside 10–100 (`0`, `-1`, `150`, `999`); 22 distinct raw `city` spellings; 6 distinct raw `auto_renew` spellings (`Yes`, `Y`, `yes`, `No`, `N`, `no`).
  * Data types: `int64` (`tenure_months`, `add_on_count`, `monthly_recharge_inr`, `channels_watched`, `support_calls_90d`, `churned`), `float64` (`age`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `next_cycle_recharge_inr`), `object` (`subscriber_id`, `city`, `plan_id`, `payment_mode`, `auto_renew`, `closure_request_logged`).
* **Recharges (`data/raw/recharges.csv`):** 13,055 rows $\times$ 6 columns; 60 exact duplicate rows; 12,995 distinct `recharge_id`s; 0 missing values; all columns loaded as `object` due to text prefixes in `amount_inr`.
  * Data quality issues: 366 `amount_inr` entries formatted as `"INR <amount>"`; 6 distinct raw `status` spellings; 10 rows with unknown `subscriber_id`s (`TP09000`–`TP09009`) not present in `subscribers.csv`.

### Cleaning Rules & Counts
No missing values were imputed in Part A so that median/mode statistics are learned strictly on the training split in Part B without test-set leakage.
* **Subscribers (`data/clean/subscribers.csv`):**
  * Removed 15 exact duplicates $\rightarrow$ **2,400 rows remain**.
  * Trimmed whitespace, lowercased, and mapped `city` variants (`Bangalore` $\rightarrow$ `Bengaluru`, `Bombay` $\rightarrow$ `Mumbai`, `Madras` $\rightarrow$ `Chennai`, `Calcutta` $\rightarrow$ `Kolkata`, `New Delhi` $\rightarrow$ `Delhi`, `Hyd` $\rightarrow$ `Hyderabad`) $\rightarrow$ Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156.
  * Mapped `auto_renew` (`Y`/`yes` $\rightarrow$ `Yes`, `N`/`no` $\rightarrow$ `No`) $\rightarrow$ No 1,355, Yes 1,045.
  * Replaced 6 out-of-range ages (`<10` or `>100`) with `NaN` $\rightarrow$ **104 missing `age`**, **114 missing `payment_mode`**, and **514 churned subscribers (21.42%)**.
* **Recharges (`data/clean/recharges.csv`) & Plans (`data/clean/plans.csv`):**
  * Removed 60 exact duplicates and 10 orphan `subscriber_id` rows $\rightarrow$ **12,985 rows remain**.
  * Lowercased `status` $\rightarrow$ `success`: 11,442, `failed`: 1,422, `pending`: 121.
  * Rebuilt **364 non-numeric `amount_inr` values** using the subscriber's `monthly_recharge_inr` and parsed `recharge_date` as `YYYY-MM-DD` $\rightarrow$ total successful recharge revenue = **INR 6,457,573**.

### SQL Results (`sql/queries.sql`)
* **Q1 — Revenue by Plan (confirmed identical via pandas `groupby`):**

| Plan Name | Total Revenue (INR) | Avg Revenue (INR) | Distinct Subscribers |
| :--- | :---: | :---: | :---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

* **Q2 — Subscribers Who Never Successfully Recharged:** **76 subscribers**, of whom **68 have `tenure_months = 0`**. An `INNER JOIN` requires matching rows in both tables, so any subscriber with zero successful recharges has no join partner and is silently dropped from the result.
* **Q3 — City Spend Ranking:**
  * `RANK() = 1` count per city: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4 (`ROW_NUMBER() = 1` is always 1 per city).
  * Kolkata top 4: `TP00074` (6,876; ranks 1 / 1 / 1), `TP00917` (6,876; 1 / 1 / 2), `TP00143` (6,582; 3 / 2 / 3), `TP01355` (6,582; 3 / 2 / 4).
  * To list "the top spender per city" including ties, `RANK()` (or `DENSE_RANK()`) should be used because `ROW_NUMBER()` arbitrarily drops tied top spenders after the first ID, while `DENSE_RANK()` only differs for positions below rank 1.
* **Q4 — Running Total for `TP00010`:** 5 successful recharge rows (`2025-10-15`, `2025-12-15`, `2026-01-15`, `2026-02-15`, `2026-03-13` at INR 498 each), reaching a running total of **INR 2,490**.

# Part B

### 1. Problem Framing

| Question | Answer |
| :--- | :--- |
| **Decision driven** | Whether to trigger a proactive retention intervention (offer/call) before the April 2026 billing cycle. |
| **Who acts & how** | The **Retention Desk** contacts flagged subscribers with targeted offers (loyalty discount, free add-on, or auto-renew call) instead of taking no action. |
| **Exact target column** | `churned` (`1` = cancelled in April 2026, `0` = retained). |
| **Target type** | Binary categorical (`0` / `1`). |
| **Error costs** | False Negative (missed churner) = **INR 1,200** lost revenue; False Positive (unnecessary offer) = **INR 300** offer cost. |

* **Class balance:** 514 churners out of 2,400 subscribers (**21.42%**).

### 2. Splits, Features & Data Leakage
* **Engineered features (`features.py`):** `n_success_6m`, `n_failed_6m`, and `recency_days` computed from `recharges.csv` as of `2026-03-31` (`recency_days` is missing for 76 subscribers with no successful recharge). Total modeling features: 12 numeric + 4 categorical = 16 raw columns.
* **Three-way stratified split (`random_state=42`):**
  * **Training (`1,440` rows, 308 churners):** Used exclusively to fit imputers, scalers, encoders, and model hyperparameters.
  * **Validation (`480` rows, 103 churners):** Used to compare models, diagnose overfitting, and select the cost-optimal probability threshold.
  * **Test (`480` rows, 103 churners):** Held out completely and evaluated **only once** after model and threshold selection.
  * *Explicit confirmation:* No imputer, scaler, encoder, or threshold search ever saw validation (for fitting) or test rows; sets were strictly used in the order `train` $\rightarrow$ `val` $\rightarrow$ `test`.
* **Leakage experiment:** Columns known only after `2026-03-31` are `closure_request_logged` (logged during exit in April 2026) and `next_cycle_recharge_inr` (known only after the next cycle completes). Including them inflates Random Forest validation accuracy to **0.983** and F1 to **0.961**, compared to **~0.82** accuracy and **~0.51** F1 without them. A leaky model is unusable in production because closure logs and next-cycle payments do not exist at prediction time on March 31.

### 3. Preprocessing Without Leakage
* `ColumnTransformer` fit on `X_train` only produces **31 output columns** with **0 remaining NaNs**.
* Learned `age` median: **38.0**; learned `tenure_months` scaler mean: **22.65** vs. full-dataset mean **22.46** (they differ slightly because `X_train` is a 60% sample rather than the full 2,400 rows).

### 4. Baselines & Decision Tree Depth Sweep (Validation Set)
* **Majority-class baseline:** Accuracy = **0.785**, Churn F1 = **0.000**.
* **Default Logistic Regression (`max_iter=1000`):** Accuracy = **0.833**, Precision = **0.646**, Recall = **0.495**, F1 = **0.560**.
* **Unrestricted Decision Tree:** Train Accuracy = **1.000**, Val F1 = **0.460**; **Default Random Forest:** Train Accuracy = **1.000**, Val F1 = **0.510**.
* **Decision Tree `max_depth` sweep:** Depth 1 (Train 0.815 / Val F1 0.000), Depth 3 (0.831 / 0.378), Depth 5 (0.865 / 0.506), **Depth 6 (0.883 / 0.545)**, Depth 8 (0.924 / 0.489), Depth 10 (0.957 / 0.440). As depth increases past 6, training accuracy climbs toward memorization while validation F1 drops because a greedy tree splits on sample-specific noise.

### 5. Cross-Validation Tuning (`StratifiedKFold(n_splits=5)`)
* **Logistic Regression (5 candidates):** Best `C=100` $\rightarrow$ CV F1 = **0.507** (std **0.035**).
* **Random Forest (45 candidates $\times$ 5 folds = 225 fits):** Best `max_depth=8, max_features=5, n_estimators=100` $\rightarrow$ CV F1 = **0.439** (std **0.061**).
* **Stability:** Logistic Regression has lower fold-to-fold variance (std 0.035 vs. 0.061) because linear decision boundaries are less sensitive to small subsample shifts than deep trees, ensuring more predictable real-world performance.

### 6. Cost-Based Thresholding & Final Test Evaluation
* **Validation threshold sweep (`0.10`–`0.90`, step `0.05`):**
  * **Random Forest:** Optimal threshold = **0.30** (Validation cost = **INR 53,100**).
  * **Logistic Regression:** Optimal threshold = **0.20** (Validation cost = **INR 56,400**).
* **One-time Test Set Results (`480` subscribers, `103` actual churners):**

| Model / Policy | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Selected)** | **0.30** | **310** | **67** | **29** | **74** | **0.525** | **0.718** | **0.607** | **54,900** |
| Logistic Regression | 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
| Policy: No Action | — | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | 123,600 |
| Policy: Offer Everybody | — | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | 144,000 |

* **Model Choice:** Selected **Random Forest** (`t=0.30`) because it achieved the lowest cost on the validation set (`INR 53,100` vs. `INR 56,400`) without peeking at test results. On the test set, it achieves **INR 54,900** cost (44.4% of no-action cost, well below the INR 74,160 cap), **0.718** recall ($\ge 0.55$), and **0.607** F1 ($\ge 0.50$), while limiting false-positive outreach to 67 subscribers compared to 102 for Logistic Regression.

### 7. Feature Explainability & Persistence
* **Top 5 Random Forest Importances:** `num__support_calls_90d` (**0.1961**), `num__recency_days` (**0.0906**), `num__tenure_months` (**0.0818**), `num__n_success_6m` (**0.0786**), `num__hd_hours_per_week` (**0.0668**).
* **Logistic Regression Signs:** `support_calls_90d` (**+1.075**, more complaints strongly raise churn odds), `tenure_months` (**-0.511**, longer-tenured subscribers are much less likely to leave), `n_failed_6m` (**+0.211**, payment failures increase involuntary/frustration churn).
* Saved to `outputs/churn_model.joblib` and verified identical reload predictions on `outputs/test_scores.csv`.

# Part C

### 1. K-Means Clustering (`K=2..8`)

| K | Inertia | Silhouette Score |
| :---: | :---: | :---: |
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| **4** | **2193.9** | **0.340** |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

* **Why $K=4$:** Inertia always decreases as $K$ grows because adding centroids shrinks within-cluster squared distances (reaching 0 at $K=N$), while $K=2$ maximizes silhouette simply by splitting high-usage and low-usage subscribers into two coarse halves. Neither metric alone picks $K$; $K=4$ sits right at the elbow bend while separating actionable business personas (Premium, At-Risk, Steady Mid-Tier, Budget Casual).

### 2. Segment Profiles (`K=4`) & Hand Verification

| Segment ID | Segment Name | Size | Mean Tenure (mo) | Mean Weekly Hours | Mean Recharge (INR) | Churn Rate | Recommended Action |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 2 | **Premium** | 480 | 34.2 | 33.6 | 942.32 | 10.6% | Priority 24h tech support & loyalty perks |
| 3 | **At-Risk** | 784 | 6.3 | 14.9 | 513.51 | 32.8% | Proactive retention offer & auto-renew setup |
| 1 | **Steady Mid-Tier** | 543 | 34.2 | 22.2 | 559.73 | 13.4% | Periodic HD/sports add-on upsell |
| 0 | **Budget Casual** | 593 | 23.6 | 7.1 | 301.33 | 22.4% | Low-cost annual lock-in / regional pack |

* **New Subscriber Assignment (`tenure=4, hours=15, recharge=520`):** Standardized Euclidean distances to centroids are `1.708` (Budget Casual), `2.094` (Steady Mid-Tier), `3.117` (Premium), and **`0.153` (At-Risk)**—matching `kmeans.predict()` (`At-Risk`). Saved to `outputs/segments.csv`.

### 3. Collinearity & Spend Regression (`1,508` Train / `378` Test Active Subscribers)
* **Highly correlated viewing pairs ($|r| > 0.90$):** `hours_watched_per_week` $\leftrightarrow$ `hd_hours_per_week` (**0.979**), `hours_watched_per_week` $\leftrightarrow$ `sports_hours_per_week` (**0.947**), `hours_watched_per_week` $\leftrightarrow$ `channels_watched` (**0.938**), `hd_hours_per_week` $\leftrightarrow$ `sports_hours_per_week` (**0.927**), `hd_hours_per_week` $\leftrightarrow$ `channels_watched` (**0.921**).
* **Regression Results:**
  * **OLS:** Test $R^2$ = **0.9930**, MAE = **20.16**, RMSE = **24.70**.
  * **Ridge (`best alpha=0.01`, CV $R^2=0.9941$):** Test $R^2$ = **0.9930**, MAE = **20.16**, RMSE = **24.70**.
  * **Lasso (`best alpha=0.1`, CV $R^2=0.9941$):** Test $R^2$ = **0.9930**, MAE = **20.11**, RMSE = **24.65**.
* **Feature Selection & Stability:** Lasso shrinks `tenure_months`, `hours_watched_per_week`, and `channels_watched` to **0.0** because `hd_hours_per_week` and `sports_hours_per_week` already capture total viewing intensity, making total hours and channel count redundant. Across 5 random 80% subsamples, the population standard deviation (`ddof=0`) of the `hours_watched_per_week` coefficient drops from **1.95** (OLS) to **0.90** (Ridge `alpha=30`), showing that individual OLS weights should not be trusted as causal effects when predictors are collinear.

### 4. Revenue at Risk (`outputs/retention_priority.csv`)
* Sum of `revenue_at_risk_inr` across top 15 test subscribers: **INR 8,716.53**; actual churned in top 15: **12 / 15** (80% vs. 21% base rate).
* *Note:* This priority list is constructed from the held-out test set whose April 2026 churn outcomes are already known, illustrating the ranking workflow rather than a live forward-looking forecast.

# Part D

### 1. API Client (`llm_client.py`)
* **(a) Auth/URL errors:** Missing `Authorization` returns **401**; wrong URL returns **404** (both raise immediately without retrying).
* **(b) Truncation:** `max_tokens=3` returns `finish_reason = "length"` and triggers a truncation warning.
* **(c) Statelessness:** Asking `"What is my name?"` alone returns `"I do not know your name."`; passing prior turns returns `"Your name is Asha."`.
* **(d) Rate-limit backoff:** 30 sequential calls trigger 3 HTTP `429` responses (every 9th call) and recover cleanly using **33 total `post()` calls**.

### 2. Ticket Classification (`146` Readable Tickets)

| Prompt Strategy | Valid Format | Accuracy | 429 Retries |
| :--- | :---: | :---: | :---: |
| **Weak** | 0 / 146 | 0 / 146 (0.00%) | 18 |
| **Strong Zero-Shot** | 146 / 146 | 123 / 146 (84.25%) | 18 |
| **Few-Shot (13 examples)** | **146 / 146** | **142 / 146 (97.26%)** | 18 |

* **Analysis of the 4 Few-Shot Misses (`T0009`, `T0026`, `T0054`, `T0096`):** All 4 are mixed-intent tickets where the customer mentions a secondary topic in passing (e.g., *"I do not want to cancel, but there is no signal..."* or *"I want to cancel my subscription because the picture keeps freezing"*), causing keyword/example overlap to trigger the negated or secondary category. Adding negative-intent few-shot examples (e.g., *"do not want to cancel"*) and instructing the model to prioritize the primary action requested would resolve them.
* **Chain-of-Thought (CoT) Trade-off:** CoT prompting is worth the extra completion tokens for complex multi-step reasoning (such as calculating prorated refunds across multiple policy clauses), whereas it is unnecessary overhead for single-label routing where concise few-shot prompts already achieve 97.3% accuracy.

### 3. Validated Structured Extraction (`outputs/ticket_extractions.jsonl`)
* **Pydantic validation demo:** String `"3"` coerces to `int(3)`; `urgency=9` raises `less_than_equal`; `category="refund"` raises `literal_error`.
* **Extraction run (`150` tickets):** **118** valid on first attempt, **28** valid after retry (`VALIDATION ERROR` feedback loop), **4** recorded as `manual_review` (the unreadable `"..."` tickets), and **23** HTTP `429` retries recovered without crashing. In production, `manual_review` records route directly to a human support queue for manual inspection.

### 4. Retrieval-Augmented Policy Assistant (`outputs/rag_eval.csv`)
* **Chunking (`size=400, overlap=60`):** **13 chunks** across 5 policy files (`cancellation` 2, `plan_change` 3, `recharge_and_refund` 3, `retention_offers` 3, `technical_support` 2).
* **Retrieval Evaluation (`12` answerable, `4` unanswerable):**
  * **Semantic Vector Search:** Hit@3 = **12 / 12**, Hit@1 = **12 / 12**; answerable top-1 similarity = **0.334 to 0.637** (mean **0.514**); unanswerable top-1 similarity = **[0.069, -0.047, 0.295, 0.304]**.
  * **Keyword Baseline:** Top-1 accuracy = **9 / 12**. Semantic search beats keyword matching because users paraphrase policy terms (e.g., *"top-up money"* vs. *"recharge amount"*, *"breaking up"* vs. *"pixelation"*), and among unanswerable questions, *"Does the company offer a student discount?"* scores highest (`0.304`) due to overlapping discount/plan vocabulary in `retention_offers_policy.txt`.
* **Calibration & Grounding (`threshold = 0.32`):** Chosen midpoint (`0.32`) separates answerable (`min 0.334`) and unanswerable (`max 0.304`) queries by a thin margin of **~0.030** (so a different embedding model could shift borderline queries). Grounded prompt answers **12 / 12** answerable questions with the exact expected fact and returns `"I don't have enough information to answer that."` for all **4 / 4** unanswerable questions, whereas the ungrounded prompt hallucinates a fabricated `"3 working days / INR 500"` answer on every query.
* **Chunk Size Comparison (`size=200, overlap=30`):** Produces **25 chunks**; expected fact appears in top-3 chunks for **11 / 12** questions, and grounded answers contain the fact for **8 / 12** questions. Smaller chunks split single policy rules across chunk boundaries, separating conditions from their resolution timelines.

### 5. Retention Copilot (`copilot.py` $\rightarrow$ `outputs/retention_briefs.jsonl`)
* **Validation Summary:** **15 / 15** briefs valid and policy-consistent (**14 `High`**, **1 `Medium`**).
* **Action Distribution & Policy Verification (`retention_offers_policy.txt`):**

| Risk Band & Condition | Policy Rule (`retention_offers_policy.txt`) | Brief Action Generated | Count |
| :--- | :--- | :--- | :---: |
| `High` + `failed_recharges_6m >= 3` | Auto-renew setup call + 7-day grace extension | `"Offer an auto-renew setup call and a 7 day grace extension."` | 4 |
| `High` + `tenure_months >= 12` (<3 fails) | 15% loyalty discount on next 3 recharges | `"Offer a loyalty discount of 15 percent on the next three recharges."` | 4 |
| `High` + `tenure_months < 12` (<3 fails) | Free add-on pack for 2 months | `"Offer a free add-on pack for 2 months."` | 6 |
| `Medium` or `Low` | Retention offers apply only to `High` risk | `"No retention offer applies; keep monitoring the account."` | 1 |

# Limitations and Next Steps

1. **Synthetic Data & Static Snapshot:** All 2,400 subscribers and 13,055 recharges are synthetically generated around a single cutoff (`2026-03-31`); real subscriber behavior exhibits seasonal sports/festival spikes and non-stationary churn drift that require rolling time-based backtesting.
2. **Offline Deterministic Mock LLM:** `mock_llm.py` relies on keyword/stem heuristics and fixed rules rather than true generative reasoning; before live deployment, prompts and Pydantic retry loops should be benchmarked on live OpenRouter models (`LLM_MODE=live`) for edge-case phrasing.
3. **Test-Set Revenue-at-Risk Ranking:** The top-15 priority list in Part C is scored on the held-out test split to demonstrate evaluation metrics; in production, the pipeline must score the entire active subscriber base (`churned == 0`) ahead of the upcoming billing cycle.
4. **Thin RAG Similarity Margin (`~0.030`):** The gap between the lowest answerable similarity (`0.334`) and highest unanswerable similarity (`0.304`) is narrow; adding a cross-encoder reranker or query expansion would widen separation and prevent false refusals on paraphrased customer questions.