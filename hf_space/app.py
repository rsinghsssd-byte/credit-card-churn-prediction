"""FastAPI backend for Credit Card Churn Prediction (Hugging Face Docker Space).

Serves the trained XGBoost (unweighted, depth=3, raw_18) model plus live
parent-aggregated SHAP explanations and plain-English retention actions.
"""

from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BUNDLE_PATH = Path(__file__).parent / "model_bundle.joblib"
bundle = joblib.load(BUNDLE_PATH)

preprocessor = bundle["preprocessor"]
model = bundle["model"]
feature_names: List[str] = bundle["feature_names"]
numeric_cols: List[str] = bundle["numeric_cols"]
categorical_cols: List[str] = bundle["categorical_cols"]
DEFAULT_T_STAR: float = float(bundle["t_star"])
DEFAULT_ECON: Dict[str, float] = bundle["default_economics"]

explainer = shap.TreeExplainer(model)
EXPECTED_VALUE: float = float(np.asarray(explainer.expected_value).ravel()[0])

ACTION_MAP = {
    "Total_Trans_Ct": ("Unusual transaction count pattern", "Review swipe frequency and trigger a 30-day swipe-streak bonus."),
    "Total_Trans_Amt": ("Unusual annual spend level", "Offer category-based cashback aligned to spend history."),
    "Total_Ct_Chng_Q4_Q1": ("Drop in Q4-vs-Q1 transaction frequency", "Send a targeted re-engagement spend bonus."),
    "Total_Amt_Chng_Q4_Q1": ("Drop in Q4-vs-Q1 transaction amount", "Offer limited-time bonus points on top spend categories."),
    "Total_Revolving_Bal": ("Unusual revolving balance signal", "Review primary-card usage; pitch rewards or installment perks."),
    "Months_Inactive_12_mon": ("Extended inactivity window", "Launch a reactivation nudge with an easy-redeem incentive."),
    "Contacts_Count_12_mon": ("High customer-service contact count", "Schedule a proactive service-recovery call with a senior agent."),
    "Total_Relationship_Count": ("Thin banking relationship (few products)", "Cross-sell bundled product perks or loyalty tier upgrade."),
    "Avg_Utilization_Ratio": ("Unusual credit utilization", "Check competitor wallet share; offer a balance/spend promo."),
    "Credit_Limit": ("Credit-limit risk profile", "Review limit competitiveness and fee-waiver eligibility."),
}


def map_to_parent(col_name: str) -> str:
    for cat in categorical_cols:
        if col_name == cat or col_name.startswith(cat + "_"):
            return cat
    return col_name


class PredictRequest(BaseModel):
    Customer_Age: int = Field(45, ge=18, le=100)
    Gender: str = "F"
    Dependent_count: int = Field(2, ge=0, le=10)
    Education_Level: str = "Graduate"
    Marital_Status: str = "Married"
    Income_Category: str = "$40K - $60K"
    Card_Category: str = "Blue"
    Months_on_book: int = Field(36, ge=0, le=120)
    Total_Relationship_Count: int = Field(4, ge=1, le=6)
    Months_Inactive_12_mon: int = Field(2, ge=0, le=12)
    Contacts_Count_12_mon: int = Field(2, ge=0, le=12)
    Credit_Limit: float = Field(8000.0, gt=0)
    Total_Revolving_Bal: int = Field(1000, ge=0)
    Total_Amt_Chng_Q4_Q1: float = Field(0.75, ge=0)
    Total_Trans_Amt: int = Field(3500, ge=0)
    Total_Trans_Ct: int = Field(60, ge=0)
    Total_Ct_Chng_Q4_Q1: float = Field(0.70, ge=0)
    Avg_Utilization_Ratio: float = Field(0.15, ge=0, le=1.0)
    threshold: float = Field(DEFAULT_T_STAR, ge=0.01, le=0.99)
    v_saved: float = Field(DEFAULT_ECON["v"], ge=0)
    c_offer: float = Field(DEFAULT_ECON["c"], ge=0)
    r_persuasion: float = Field(DEFAULT_ECON["r"], ge=0, le=1.0)


def score_customer(req: PredictRequest) -> dict:
    row_raw = {col: getattr(req, col) for col in numeric_cols + categorical_cols}
    df_in = pd.DataFrame([row_raw])
    X_arr = preprocessor.transform(df_in)
    X_proc = pd.DataFrame(X_arr, columns=feature_names)

    prob = float(model.predict_proba(X_proc)[0, 1])
    sv = np.asarray(explainer.shap_values(X_proc), dtype=float)[0]

    # Sum one-hot dummy SHAP values back to original 18 parent features
    parent_shap: Dict[str, float] = {col: 0.0 for col in numeric_cols + categorical_cols}
    for fname, val in zip(feature_names, sv):
        parent_shap[map_to_parent(fname)] += float(val)

    drivers = sorted(
        [
            {"feature": feat, "value": row_raw[feat], "shap": round(val, 5)}
            for feat, val in parent_shap.items()
        ],
        key=lambda d: abs(d["shap"]),
        reverse=True,
    )

    actions = []
    for d in sorted(drivers, key=lambda x: -x["shap"]):
        if d["shap"] <= 0:
            break
        reason, action = ACTION_MAP.get(
            d["feature"],
            (f"Elevated risk signal from {d['feature']}", "Review account history before outreach."),
        )
        actions.append({
            "feature": d["feature"],
            "value": d["value"],
            "shap": d["shap"],
            "reason": reason,
            "action": action,
        })
        if len(actions) >= 3:
            break

    flagged = prob >= req.threshold
    expected_net_value = prob * req.r_persuasion * req.v_saved - req.c_offer

    return {
        "source": "Hugging Face API",
        "model": "XGBoost (unweighted, depth=3)",
        "churn_probability": round(prob, 6),
        "threshold": req.threshold,
        "flagged": bool(flagged),
        "expected_net_value": round(float(expected_net_value), 2),
        "expected_value_base": round(EXPECTED_VALUE, 5),
        "top_drivers": drivers[:10],
        "all_shap": {k: round(v, 5) for k, v in parent_shap.items()},
        "actions": actions,
    }


app = FastAPI(title="Credit Card Churn Predictor API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "model": "XGBoost (unweighted, depth=3)", "t_star": DEFAULT_T_STAR}


@app.post("/predict")
def predict(req: PredictRequest):
    return score_customer(req)
