# Credit Card Churn Prediction

A clean, interview-ready, beginner-readable machine learning project predicting credit card customer attrition on `data/raw/BankChurners.csv`. Built as a single well-commented Jupyter notebook (`notebooks/credit_card_churn.ipynb`) using **18 clean features** and **zero heavy frameworks**—designed so every line, decision, metric, and chart can be defended clearly in a Data Analytics / Risk Analyst interview.

---

## Business Problem

Acquiring a new cardholder is far more expensive than retaining an existing one. By ranking accounts by churn risk and picking an economically optimal decision threshold, a retention team can target limited offer budgets toward high-risk customers rather than discounting the whole portfolio.

- **Formulation:** Binary classification (`Attrited Customer = 1`, `Existing Customer = 0`)
- **Primary metric:** **PR-AUC (Average Precision)**, paired with **ROC-AUC**, **Precision / Recall / F1**, **Brier score** (probability reliability), and **expected dollar Net Gain**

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
  5. **Used the clean `18` raw features (`raw_18`)** across every model (`13` numeric + `5` categorical → `36` encoded columns).
  6. **Disjoint stratified split:** `Train` = `7,088` (`69.99%`), `Val` = `1,519` (`15.00%`), untouched `Test` = `1,520` (`15.01%`); zero index overlap; every split within `0.02 pp` of the full `16.066%` churn rate.

---

## Project Structure

```text
.
├── data/raw/BankChurners.csv          # Input dataset (read-only)
├── notebooks/credit_card_churn.ipynb  # Main executed notebook (9 clean sections)
├── figures/                           # 10 high-DPI PNG charts (01–10)
├── outputs/
│   ├── metrics_summary.csv            # CV mean/std, Val, and Test metrics (0 NaNs)
│   └── threshold_results.csv          # Val threshold sweep & sensitivity table (0 NaNs)
├── frontend/                          # Instant-load Vercel app (React + Vite + exact JS TreeSHAP)
├── hf_space/                          # Ready-to-deploy Hugging Face Docker Space (FastAPI + SHAP)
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

## Interactive Web App (Vercel Frontend + Optional Hugging Face API)

The `frontend/` folder is a **zero-cold-start** React + Vite app that runs the **exact** exported `XGBoost (unweighted, depth=3)` model (318 trees) and **exact Lundberg TreeSHAP** directly in the browser—verified against Python `xgboost` + `shap.TreeExplainer` (`max |prob_diff| = 4.90e-7`, `max |shap_diff| = 5.00e-6`). It also automatically calls the live **Hugging Face Spaces FastAPI backend** (`hf_space/`) whenever `VITE_API_URL` is configured, falling back seamlessly to the instant in-browser engine if the backend sleeps or is unset.

### Run Frontend Locally
```bash
cd frontend
npm install
npm run dev
```

### Deploy to Vercel (Instant Live Link)
1. Import `rsinghsssd-byte/credit-card-churn-prediction` on [vercel.com](https://vercel.com).
2. Set **Root Directory** to `frontend` (Framework Preset: `Vite`, Build Command: `npm run build`, Output Directory: `dist`).
3. Click **Deploy** — live in ~20 seconds with zero cold start!

### Optional: Deploy Backend to Hugging Face Spaces (`hf_space/`)
1. Create a new **Docker** Space on [huggingface.co/spaces](https://huggingface.co/spaces).
2. Upload the contents of `hf_space/` (`Dockerfile`, `app.py`, `requirements.txt`, `README.md`, `model_bundle.joblib`).
3. Copy the Space URL (`https://<user>-<space>.hf.space`) into Vercel's Environment Variables as **`VITE_API_URL`**, then redeploy Vercel.

---

## Model Comparison Results (`outputs/metrics_summary.csv`)

Evaluated at default threshold `0.50` across **5-fold Stratified CV (`Train_Val`)**, **Validation (`Val`)**, and the untouched **Test** set—all using the exact same `raw_18` features.

### Untouched Test Set (threshold = `0.50`)

| Model | Features | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (`most_frequent`) | `raw_18` | 0.1605 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.8395 | 0.1605 |
| Logistic Regression (`balanced`) | `raw_18` | 0.7086 | 0.9120 | 0.5158 | 0.8033 | 0.6282 | 0.8474 | 0.1086 |
| Decision Tree (`depth=4`, `balanced`) | `raw_18` | 0.6810 | 0.9351 | 0.5243 | 0.8852 | 0.6585 | 0.8526 | 0.0943 |
| **XGBoost (`unweighted`, `depth=3`)** | `raw_18` | **0.9691** | **0.9920** | **0.9808** | **0.8361** | **0.9027** | **0.9711** | **0.0247** |

### 5-Fold Stratified CV (`Train_Val`, mean ± std) & Validation Set

| Model | Split | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (`most_frequent`) | CV | 0.1607 ± 0.0003 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.8393 ± 0.0003 | 0.1607 ± 0.0003 |
| Dummy (`most_frequent`) | Val | 0.1606 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.8394 | 0.1606 |
| Logistic Regression | CV | 0.7511 ± 0.0238 | 0.9272 ± 0.0036 | 0.5212 ± 0.0291 | 0.8460 ± 0.0259 | 0.6441 ± 0.0153 | 0.8494 ± 0.0137 | 0.1083 ± 0.0073 |
| Logistic Regression | Val | 0.7534 | 0.9357 | 0.5304 | 0.8934 | 0.6656 | 0.8558 | 0.1098 |
| Decision Tree (`depth=4`) | CV | 0.7496 ± 0.0240 | 0.9472 ± 0.0066 | 0.5746 ± 0.0371 | 0.9075 ± 0.0158 | 0.7032 ± 0.0294 | 0.8765 ± 0.0157 | 0.0866 ± 0.0060 |
| Decision Tree (`depth=4`) | Val | 0.7577 | 0.9461 | 0.5813 | 0.8934 | 0.7044 | 0.8795 | 0.0813 |
| **XGBoost (`unweighted`, `depth=3`)** | CV | **0.9729 ± 0.0077** | **0.9939 ± 0.0022** | **0.9341 ± 0.0162** | **0.8973 ± 0.0222** | **0.9151 ± 0.0113** | **0.9733 ± 0.0034** | **0.0201 ± 0.0026** |
| **XGBoost (`unweighted`, `depth=3`)** | Val | **0.9671** | **0.9933** | **0.9381** | **0.8689** | **0.9021** | **0.9697** | **0.0223** |

**Unweighted vs. `scale_pos_weight` reliability check (`Val`, actual churn rate `0.1606`):** `XGBoost (unweighted, depth=3)` beat `scale_pos_weight` on both PR-AUC (`0.9671` vs. `0.9650`) and Brier score (`0.0223` vs. `0.0300`), keeping mean predicted probability (`0.1556`) right next to the true churn rate (`0.1606`) while `scale_pos_weight` inflated it to `0.2081`.

---

## Business-Threshold Net-Gain Results (`outputs/threshold_results.csv`)

Using **illustrative** retention assumptions (not real bank financials): saved value `V = $200`, offer cost `C = $20`, persuasion rate `r = 0.40`.

$$\text{Net Gain}(t) = \text{TP}(t) \times (r \cdot V - C) - \text{FP}(t) \times C$$

Threshold `t*` was chosen **strictly on Validation** (`t* = 0.21`, Val Net Gain = `$13,100.00`) and applied **without re-tuning** to the untouched **Test** set (`1,520` accounts, `244` actual churners):

| Policy (Test Set) | Threshold | Flagged | % Contacted | TP | FP | FN | Precision | Recall | Test Net Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive default | `0.50` | 208 | 13.68% | 204 | 4 | 40 | 0.9808 | 0.8361 | `$12,160.00` |
| **Val-optimal (`t*`)** | **`0.21`** | **266** | **17.50%** | **223** | **43** | **21** | **0.8383** | **0.9139** | **`$12,520.00`** |

Lowering the cutoff from `0.50` to `0.21` catches **19 additional churners** for **39 extra offers**, adding **`+$360.00`** in simulated net gain on the 1,520-account Test slice.

### Persuasion-Rate Sensitivity (`t*` chosen on Val, evaluated on Test)

| Persuasion Rate `r` | Val `t*` | Val Net Gain | Test % Contacted | Test TP | Test FP | Test Precision | Test Recall | Test Net Gain |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.25` | `0.35` | `$6,260.00` | 15.72% | 218 | 21 | 0.9121 | 0.8934 | `$6,120.00` |
| `0.40` | `0.21` | `$13,100.00` | 17.50% | 223 | 43 | 0.8383 | 0.9139 | `$12,520.00` |
| `0.60` | `0.16` | `$22,420.00` | 18.95% | 228 | 60 | 0.7917 | 0.9344 | `$21,600.00` |

---

## Key Visuals

- [01_eda_behavioral_distributions.png](figures/01_eda_behavioral_distributions.png) — Retained vs. churned behavioral distributions
- [02_eda_categorical_churn_rates.png](figures/02_eda_categorical_churn_rates.png) — Churn rates and segment counts across categories
- [03_decision_tree_rules.png](figures/03_decision_tree_rules.png) — Interpretable `max_depth=4` Decision Tree rules
- [04_calibration_curve.png](figures/04_calibration_curve.png) — Unweighted vs. `scale_pos_weight` reliability curves
- [05_roc_and_pr_curves.png](figures/05_roc_and_pr_curves.png) — Side-by-side ROC and Precision-Recall curves (Test set)
- [06_threshold_net_gain.png](figures/06_threshold_net_gain.png) — Validation Net Gain and Precision/Recall vs. threshold
- [07_shap_beeswarm.png](figures/07_shap_beeswarm.png) — Top 15 global SHAP churn drivers
- [08_shap_global_importance.png](figures/08_shap_global_importance.png) — Parent-aggregated Mean `|SHAP|` vs. XGBoost Gain
- [09_shap_waterfall_tp.png](figures/09_shap_waterfall_tp.png) — Local SHAP explanation for a high-risk True Positive (`row 9388`, `p=0.993`)
- [10_shap_waterfall_fn.png](figures/10_shap_waterfall_fn.png) — Local SHAP error analysis for a missed False Negative (`row 10113`, `p=0.209`)

![ROC and Precision-Recall Curves](figures/05_roc_and_pr_curves.png)
![SHAP Beeswarm](figures/07_shap_beeswarm.png)

---

## Actionable Retention Strategies (Tied to Top SHAP Drivers)

Ranked by **parent-aggregated mean `|SHAP|`** on the untouched Test set:

1. **`Total_Trans_Ct` (`2.1194`) & `Total_Trans_Amt` (`1.2565`):** Churned accounts swipe ~39% less often (median `43` vs. `71`). **Action:** Trigger 30-day swipe-streak or category spend-back bonuses when transaction velocity dips.
2. **`Total_Revolving_Bal` (`0.8334`):** Median balance drops to `$0` for churners vs. `$1,364` for retained accounts. **Action:** Monitor accounts shifting to zero revolving balance paired with declining usage; offer primary-card rewards boosts or installment perks.
3. **`Total_Ct_Chng_Q4_Q1` (`0.4528`) & `Total_Amt_Chng_Q4_Q1` (`0.3950`):** Falling Q4-vs-Q1 velocity is an early disengagement signal. **Action:** Fire automated re-engagement nudges after a sharp quarter-over-quarter drop.
4. **`Total_Relationship_Count` (`0.3721`):** Thin relationships (1–2 products) churn more readily. **Action:** Cross-sell fee-free checking, savings, or loyalty bundles to deepen stickiness.
5. **`Months_Inactive_12_mon` (`0.3251`) & `Contacts_Count_12_mon` (`0.1823`):** Extended inactivity and repeated service contacts signal friction. **Action:** Route high-contact customers to proactive service-recovery calls rather than promotional emails.

---

## Interview Walkthrough (Q&A)

1. **Why PR-AUC over accuracy?**  
   Only `16.07%` of customers churn. A useless `DummyClassifier` predicting "Existing" for everyone achieves **`83.95%` accuracy** on Test while catching **`0` of `244` churners** (`Recall = 0.0000`). PR-AUC focuses directly on the minority class across thresholds, making the gap between baselines (`0.68`–`0.71`) and XGBoost (`0.9691`) unmistakable.

2. **How was data leakage prevented?**  
   Four layers: (a) immediately dropped `CLIENTNUM` and both `Naive_Bayes_Classifier_*` columns; (b) created disjoint stratified `Train` / `Val` / `Test` splits *before* any scaling or encoding; (c) fit `StandardScaler`, `OneHotEncoder`, and `scale_pos_weight` strictly inside each CV fold or on `X_train` only; and (d) selected `t*` exclusively on `Val`, keeping `Test` untouched until final evaluation.

3. **Decision Tree vs. XGBoost trade-off?**  
   The `max_depth=4` Decision Tree gives crystal-clear if-then rules stakeholders can read aloud in 30 seconds, at the cost of much lower precision (`0.5243` vs. `0.9808` on Test) and lower PR-AUC (`0.6810` vs. `0.9691`). Shallow `depth=3` XGBoost captures nonlinear interactions while SHAP recovers both global and per-customer explainability.

4. **Why adjust the threshold below `0.50`?**  
   A `0.50` threshold assumes False Positives and False Negatives have equal cost. Under our illustrative assumptions (`V = $200`, `C = $20`, `r = 0.40`), catching a churner earns `+$60` net while a wasted offer costs `-$20` (a **3:1** asymmetry). Lowering the cutoff to `t* = 0.21` boosts Test Recall from `0.8361` to `0.9139` and increases Test Net Gain by `+$360.00`.

5. **SHAP vs. default XGBoost `gain` feature importance?**  
   Default `gain` measures training-split loss reduction and can over-weight features that split frequently (`Total_Relationship_Count` ranked #3 and `Gender` ranked #4 by `gain`, vs. #6 and #12 by Test mean `|SHAP|`). `TreeExplainer` SHAP measures each feature's average impact on **unseen Test predictions**, shows **direction** (risk up vs. down), and enables per-customer retention reason codes.

6. **What is the key limitation of a static snapshot dataset?**  
   Without monthly time stamps (`t` vs. `t+1..t+3`), some features may reflect behavior that already deteriorated *because* the customer decided to leave, which can make snapshot metrics (`0.9691` PR-AUC) look more optimistic than live future prediction. It also lacks delinquency, payment ratio, and balance-transfer signals—explaining why active churners like `row 10113` (`Total_Trans_Ct = 85`, `Total_Revolving_Bal = $2,517`, `p = 0.2089`) slipped just below `t* = 0.21`.
