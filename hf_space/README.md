---
title: Credit Card Churn Predictor API
emoji: 💳
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
short_description: FastAPI XGBoost + SHAP churn prediction endpoint
---

# Credit Card Churn Predictor API

FastAPI backend serving the simplified **XGBoost (`unweighted`, `depth=3`, `raw_18`)** churn model and live **SHAP `TreeExplainer`** attributions.

## Endpoints
- `GET /health` — model status & default optimal threshold (`t* = 0.21`)
- `POST /predict` — returns churn probability, decision flag, expected offer net value, parent-aggregated SHAP values, and plain-English retention actions.

## Example `curl`
```bash
curl -X POST https://<your-space>.hf.space/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Customer_Age": 40,
    "Gender": "F",
    "Dependent_count": 2,
    "Education_Level": "College",
    "Marital_Status": "Single",
    "Income_Category": "Less than $40K",
    "Card_Category": "Blue",
    "Months_on_book": 36,
    "Total_Relationship_Count": 4,
    "Months_Inactive_12_mon": 2,
    "Contacts_Count_12_mon": 3,
    "Credit_Limit": 5989.0,
    "Total_Revolving_Bal": 0,
    "Total_Amt_Chng_Q4_Q1": 0.311,
    "Total_Trans_Amt": 5843,
    "Total_Trans_Ct": 60,
    "Total_Ct_Chng_Q4_Q1": 0.176,
    "Avg_Utilization_Ratio": 0.0
  }'
```
