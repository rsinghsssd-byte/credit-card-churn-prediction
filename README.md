# Credit Card Churn Prediction

An end-to-end, interview-ready, beginner-readable machine learning project predicting credit card customer attrition on `data/raw/BankChurners.csv`. Built as a single well-commented Jupyter notebook (`notebooks/credit_card_churn.ipynb`) with zero heavy frameworks—designed so every line, assumption, metric, and chart can be defended clearly in a Data Analytics / Risk Analyst interview.

---

## Business Problem

Acquiring a new cardholder is far more expensive than retaining an existing one. By ranking accounts by churn risk and picking an economically optimal decision threshold, a retention team can target limited offer budgets toward high-risk customers rather than discounting the whole portfolio.

- **Formulation:** Binary classification (`Attrited Customer = 1`, `Existing Customer = 0`)
- **Primary metric:** **PR-AUC (Average Precision)**, paired with **ROC-AUC**, **Precision / Recall / F1**, **Brier score** (calibration), and **expected dollar Net Gain**

> **Static-Snapshot Limitation:** `BankChurners.csv` is a **static 12-month snapshot** of 10,127 accounts, not a multi-month panel. Some features (such as `Total_Trans_Ct` or `Months_Inactive_12_mon`) may reflect declining usage right as an account was closing. A production banking model must strictly separate the **feature observation window (`t`)** from the **future churn outcome window (`t+1..t+3`)**.

---

## Dataset Summary & Hygiene Decisions

- **Source:** Kaggle `sakshigoyal7/credit-card-customers` (`BankChurners.csv`)
- **Raw shape:** `10,127` rows × `23` columns (`10,127` unique `CLIENTNUM` IDs, `0` duplicates, `0` standard `NaN`s)
- **Class balance:** `8,500` Existing (`83.93%`) vs. `1,627` Attrited (`16.07%`)
- **Key hygiene decisions:**
  1. **Dropped `CLIENTNUM`** (arbitrary identifier; prevents ID memorization).
  2. **Dropped both `Naive_Bayes_Classifier_*` columns immediately** (severe target leakage from pre-computed author probabilities).
  3. **Kept `"Unknown"` as an explicit category** in `Education_Level` (`1,519`), `Income_Category` (`1,112`), and `Marital_Status` (`749`) — dropping them would discard `3,046` rows (`30.08%` of the dataset). Used `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` instead of fragile ordinal integer codes.
  4. **Dropped `Avg_Open_To_Buy`** after confirming exact linear identity `max |Avg_Open_To_Buy - (Credit_Limit - Total_Revolving_Bal)| = 5.68e-14` (`r = 0.9960` with `Credit_Limit`), eliminating exact multicollinearity and split SHAP attribution.
  5. **Tested 3 leak-free domain ratios via 5-fold CV ablation:** `avg_ticket_size`, `trans_per_product`, `spend_to_limit_ratio`. Unweighted XGBoost (`depth=4`) CV PR-AUC moved from `0.97162 ± 0.00776` (`raw_18`) to `0.97154 ± 0.00879` (`eng_21`, delta `-0.00008`), so `eng_21` was kept for interpretability (and `avg_ticket_size` ranked **#4** in Test mean `|SHAP|`).
  6. **Disjoint stratified split:** `Train` = `7,088` (`69.99%`), `Val` = `1,519` (`15.00%`), untouched `Test` = `1,520` (`15.01%`); zero index overlap; every split within `0.02 pp` of the full `16.066%` churn rate.

---

## Project Structure

```text
.
├── data/raw/BankChurners.csv          # Input dataset (read-only)
├── notebooks/credit_card_churn.ipynb  # Main executed notebook (all 10 sections)
├── figures/                           # 10 high-DPI PNG charts (01–10)
├── outputs/
│   ├── metrics_summary.csv            # CV mean/std, Val, and Test metrics (0 NaNs)
│   └── threshold_results.csv          # Val threshold sweep & sensitivity table (0 NaNs)
├── requirements.txt                   # Minimal pinned major/minor dependencies
└── README.md                          # Project summary & interview walkthrough
```

---

## How to Run

1. Place `BankChurners.csv` (from Kaggle `sakshigoyal7/credit-card-customers`) at `data/raw/BankChurners.csv`.
2. Create a Python 3.12 virtual environment and install dependencies:
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Execute the notebook end-to-end (with outputs saved inline):
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/credit_card_churn.ipynb
   ```

---

## Model Comparison Results (`outputs/metrics_summary.csv`)

Evaluated at default threshold `0.50` across **5-fold Stratified CV (`Train_Val`)**, **Validation (`Val`)**, and the untouched **Test** set.

### Untouched Test Set (threshold = `0.50`)

| Model | Features | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (`most_frequent`) | `raw_18` | 0.1605 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.8395 | 0.1605 |
| Logistic Regression (`balanced`) | `raw_18` | 0.7086 | 0.9120 | 0.5158 | 0.8033 | 0.6282 | 0.8474 | 0.1086 |
| Decision Tree (`depth=4`, `balanced`) | `raw_18` | 0.6810 | 0.9351 | 0.5243 | 0.8852 | 0.6585 | 0.8526 | 0.0943 |
| **XGBoost (`unweighted`, `depth=5`)** | `eng_21` | **0.9707** | **0.9929** | **0.9541** | **0.8525** | **0.9004** | **0.9697** | **0.0237** |

### 5-Fold Stratified CV (`Train_Val`, mean ± std) & Validation Set

| Model | Split | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (`most_frequent`) | CV | 0.1607 ± 0.0003 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.8393 ± 0.0003 | 0.1607 ± 0.0003 |
| Dummy (`most_frequent`) | Val | 0.1606 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.8394 | 0.1606 |
| Logistic Regression | CV | 0.7511 ± 0.0238 | 0.9272 ± 0.0036 | 0.5212 ± 0.0291 | 0.8460 ± 0.0259 | 0.6441 ± 0.0153 | 0.8494 ± 0.0137 | 0.1083 ± 0.0073 |
| Logistic Regression | Val | 0.7534 | 0.9357 | 0.5304 | 0.8934 | 0.6656 | 0.8558 | 0.1098 |
| Decision Tree (`depth=4`) | CV | 0.7496 ± 0.0240 | 0.9472 ± 0.0066 | 0.5746 ± 0.0371 | 0.9075 ± 0.0158 | 0.7032 ± 0.0294 | 0.8765 ± 0.0157 | 0.0866 ± 0.0060 |
| Decision Tree (`depth=4`) | Val | 0.7577 | 0.9461 | 0.5813 | 0.8934 | 0.7044 | 0.8795 | 0.0813 |
| **XGBoost (`unweighted`, `depth=5`)** | CV | **0.9712 ± 0.0075** | **0.9934 ± 0.0024** | **0.9321 ± 0.0128** | **0.8901 ± 0.0219** | **0.9104 ± 0.0101** | **0.9719 ± 0.0029** | **0.0210 ± 0.0029** |
| **XGBoost (`unweighted`, `depth=5`)** | Val | **0.9708** | **0.9939** | **0.9351** | **0.8852** | **0.9095** | **0.9717** | **0.0206** |

**Calibration check (`Val`, actual churn rate `0.1606`):** `XGBoost (unweighted)` achieved the best PR-AUC (`0.9708`) and lowest Brier score (`0.0206`, mean predicted prob `0.1554`), outperforming raw `scale_pos_weight` (PR-AUC `0.9695`, Brier `0.0234`, mean prob `0.1858`) and 5-fold Platt-calibrated `scale_pos_weight` (PR-AUC `0.9682`, Brier `0.0209`, mean prob `0.1594`) while keeping exact native log-odds SHAP additivity (`max_additivity_err = 5.99e-06`).

---

## Business-Threshold Net-Gain Results (`outputs/threshold_results.csv`)

Using **illustrative** retention assumptions (not real bank financials): saved value `V = $200`, offer cost `C = $20`, persuasion rate `r = 0.40`.

$$\text{Net Gain}(t) = \text{TP}(t) \times (r \cdot V - C) - \text{FP}(t) \times C$$

Threshold `t*` was chosen **strictly on Validation** (`t* = 0.15`, Val Net Gain = `$13,240.00`) and applied **without re-tuning** to the untouched **Test** set (`1,520` accounts, `244` actual churners):

| Policy (Test Set) | Threshold | Flagged | % Contacted | TP | FP | FN | Precision | Recall | Test Net Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive default | `0.50` | 218 | 14.34% | 208 | 10 | 36 | 0.9541 | 0.8525 | `$12,280.00` |
| **Val-optimal (`t*`)** | **`0.15`** | **277** | **18.22%** | **228** | **49** | **16** | **0.8231** | **0.9344** | **`$12,700.00`** |

Lowering the cutoff from `0.50` to `0.15` captures **20 additional churners** for **39 extra offers**, adding **`+$420.00`** in net gain on the 1,520-account Test slice.

### Persuasion-Rate Sensitivity (`t*` chosen on Val, evaluated on Test)

| Persuasion Rate `r` | Val `t*` | Val Net Gain | Test % Contacted | Test TP | Test FP | Test Precision | Test Recall | Test Net Gain |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.25` | `0.40` | `$6,360.00` | 14.87% | 214 | 12 | 0.9469 | 0.8770 | `$6,180.00` |
| `0.40` | `0.15` | `$13,240.00` | 18.22% | 228 | 49 | 0.8231 | 0.9344 | `$12,700.00` |
| `0.60` | `0.15` | `$22,640.00` | 18.22% | 228 | 49 | 0.8231 | 0.9344 | `$21,820.00` |

---

## Key Visuals

- [01_eda_behavioral_distributions.png](figures/01_eda_behavioral_distributions.png) — Retained vs. churned behavioral distributions
- [02_eda_categorical_churn_rates.png](figures/02_eda_categorical_churn_rates.png) — Churn rates and segment counts across categories
- [03_decision_tree_rules.png](figures/03_decision_tree_rules.png) — Interpretable `max_depth=4` Decision Tree rules
- [04_calibration_curve.png](figures/04_calibration_curve.png) — Unweighted vs. `scale_pos_weight` vs. Platt-calibrated reliability curves
- [05_roc_and_pr_curves.png](figures/05_roc_and_pr_curves.png) — Side-by-side ROC and Precision-Recall curves (Test set)
- [06_threshold_net_gain.png](figures/06_threshold_net_gain.png) — Validation Net Gain and Precision/Recall vs. threshold
- [07_shap_beeswarm.png](figures/07_shap_beeswarm.png) — Top 15 global SHAP drivers in log-odds space
- [08_shap_global_importance.png](figures/08_shap_global_importance.png) — Parent-aggregated Mean `|SHAP|` vs. XGBoost Gain
- [09_shap_waterfall_tp.png](figures/09_shap_waterfall_tp.png) — Local SHAP explanation for a high-risk True Positive (`row 7273`, `p=0.993`)
- [10_shap_waterfall_fn.png](figures/10_shap_waterfall_fn.png) — Local SHAP error analysis for a missed False Negative (`row 7412`, `p=0.149`)

![ROC and Precision-Recall Curves](figures/05_roc_and_pr_curves.png)
![SHAP Beeswarm](figures/07_shap_beeswarm.png)

---

## Actionable Retention Strategies (Tied to Top SHAP Drivers)

Ranked by **parent-aggregated mean `|SHAP|`** on the untouched Test set (`log-odds` impact):

1. **`Total_Trans_Ct` (`1.8630`) & `Total_Trans_Amt` (`0.8750`):** Churned accounts swipe ~39% less often (median `43` vs. `71`). **Action:** Trigger 30-day swipe-streak or category spend-back bonuses when transaction velocity dips into the low-activity zone.
2. **`Total_Revolving_Bal` (`0.7330`):** Median balance drops to `$0` for churners vs. `$1,364` for retained accounts. **Action:** Monitor accounts shifting to zero revolving balance paired with declining usage; offer primary-card rewards boosts or installment flexibility.
3. **`avg_ticket_size` (`0.6885`, engineered ratio):** Distinguishes everyday small-ticket users from high-ticket infrequent spenders. **Action:** Tailor merchant category offers to typical basket size rather than generic flat coupons.
4. **`Total_Ct_Chng_Q4_Q1` (`0.4362`) & `Total_Amt_Chng_Q4_Q1` (`0.3949`):** Falling Q4-vs-Q1 velocity is an early disengagement signal. **Action:** Fire automated re-engagement nudges after a sharp quarter-over-quarter drop.
5. **`Total_Relationship_Count` (`0.3394`):** Thin relationships (1–2 products) churn more readily. **Action:** Cross-sell fee-free checking, savings, or loyalty bundles to deepen stickiness.
6. **`Months_Inactive_12_mon` (`0.2936`) & `Contacts_Count_12_mon` (`0.1984`):** Extended inactivity and repeated service contacts signal friction. **Action:** Route high-contact customers to proactive service-recovery calls rather than promotional emails.

---

## Interview Walkthrough (Q&A)

1. **Why PR-AUC over accuracy?**  
   Only `16.07%` of customers churn. A useless `DummyClassifier` predicting "Existing" for everyone achieves **`83.95%` accuracy** on Test while catching **`0` of `244` churners** (`Recall = 0.0000`). PR-AUC focuses directly on the minority class (precision vs. recall across thresholds), making the gap between baselines (`0.68`–`0.71`) and XGBoost (`0.9707`) unmistakably clear.

2. **How was data leakage prevented?**  
   Four layers: (a) immediately dropped `CLIENTNUM` and both `Naive_Bayes_Classifier_*` columns; (b) created disjoint stratified `Train` / `Val` / `Test` splits *before* any scaling, encoding, or model inspection; (c) fit `StandardScaler`, `OneHotEncoder`, and `scale_pos_weight` strictly inside each CV fold or on `X_train` only; and (d) selected `t*` exclusively on `Val`, keeping `Test` untouched until final evaluation.

3. **Decision Tree vs. XGBoost trade-off?**  
   The `max_depth=4` Decision Tree gives crystal-clear if-then rules stakeholders can read aloud in 30 seconds, at the cost of much lower precision (`0.5243` vs. `0.9541` on Test) and lower PR-AUC (`0.6810` vs. `0.9707`). XGBoost captures nonlinear interactions across spend, balance, and momentum—and pairing it with SHAP recovers both global and per-customer explainability.

4. **Why adjust the threshold below `0.50`?**  
   A `0.50` threshold assumes False Positives and False Negatives have equal cost. Under our illustrative assumptions (`V = $200`, `C = $20`, `r = 0.40`), catching a churner earns `+$60` net while a wasted offer costs `-$20` (a **3:1** asymmetry). Lowering the cutoff to `t* = 0.15` boosts Test Recall from `0.8525` to `0.9344` and increases Test Net Gain by `+$420.00`.

5. **Log-odds SHAP vs. default XGBoost `gain` feature importance?**  
   Default `gain` measures training-split loss reduction and can over-weight features with many split points or high cardinality (`Total_Relationship_Count` ranked #2 and `Avg_Utilization_Ratio` ranked #4 by `gain`, vs. #7 and #12 by Test mean `|SHAP|`). Log-odds `TreeExplainer` SHAP measures exact additive impact on **out-of-sample Test predictions** (`max_additivity_err = 5.99e-06`), gives **direction** (risk up vs. down), sums **exactly** across one-hot dummy columns back to parent features, and supports single-customer reason codes.

6. **What is the key limitation of a static snapshot dataset?**  
   Without monthly time stamps (`t` vs. `t+1..t+3`), some features may reflect behavior that already deteriorated *because* the customer decided to leave, which can make snapshot metrics (like `0.9707` PR-AUC) look more optimistic than live future prediction. It also lacks delinquency, payment ratio, and competitor balance-transfer signals—explaining why high-balance churners like `row 7412` (`Total_Revolving_Bal = $2,378`, `p = 0.1486`) slipped just below `t* = 0.15`.
