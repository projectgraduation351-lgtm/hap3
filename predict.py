"""
CardioPredict AI — Inference module
Works with model_bundle.joblib produced by the industry pipeline.

The bundle contains a full sklearn Pipeline (preprocessing + model),
so we just need to reconstruct the same feature engineering and pass
a DataFrame — the pipeline handles imputation and scaling internally.
"""
import json, time, warnings
from functools import lru_cache
from pathlib   import Path

import joblib
import numpy  as np
import pandas as pd

warnings.filterwarnings("ignore")

_BASE      = Path(__file__).parent
_ARTIFACTS = _BASE / "artifacts"
MODEL_FILE = _ARTIFACTS / "model_bundle.joblib"
MODEL_VER  = "1.0.0"

# Feature display names for the API response
DISPLAY = {
    "age":"Age","sex":"Sex","cp":"Chest Pain Type",
    "trestbps":"Resting Blood Pressure","chol":"Cholesterol",
    "fbs":"Fasting Blood Sugar","restecg":"Resting ECG",
    "thalch":"Max Heart Rate","thalach":"Max Heart Rate",
    "exang":"Exercise Angina","oldpeak":"ST Depression",
    "slope":"ST Slope","ca":"Major Vessels","thal":"Thalassemia",
    "age_x_chol":"Age × Cholesterol","chol_age_ratio":"Age-Normalised Cholesterol",
    "age_x_bp":"Age × Blood Pressure","exang_x_oldpeak":"Angina × ST Depression",
    "hr_reserve_deficit":"Heart Rate Reserve Deficit",
    "hr_reserve_ratio":"Heart Rate Reserve Ratio",
    "bp_x_hr":"BP × Heart Rate","oldpeak_x_slope":"ST Depression × Slope",
    "ca_x_thal":"Vessels × Thalassemia",
}

RECOMMENDATIONS = {
    "High": [
        "Immediate referral to a cardiologist is strongly recommended.",
        "Initiate lipid-lowering therapy assessment (statin consideration).",
        "Continuous BP monitoring and antihypertensive therapy review.",
        "Schedule stress ECG and echocardiogram within 2 weeks.",
        "Structured cardiac rehabilitation programme advised.",
    ],
    "Moderate": [
        "Schedule follow-up cardiovascular assessment within 3 months.",
        "Mediterranean-style diet modification recommended.",
        "Encourage 150+ minutes of moderate aerobic activity per week.",
        "Monitor HbA1c and fasting glucose every 6 months.",
        "Consider preventive statin therapy evaluation.",
    ],
    "Low": [
        "Continue current healthy lifestyle habits.",
        "Annual cardiovascular screening recommended.",
        "Maintain blood pressure below 120/80 mmHg.",
        "Keep LDL cholesterol below 100 mg/dL.",
        "Annual physical activity assessment encouraged.",
    ],
}


# ─── Load model once ──────────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def _load() -> dict:
    if not MODEL_FILE.exists():
        raise RuntimeError(
            f"model_bundle.joblib not found at {MODEL_FILE}.\n"
            f"Upload it to the artifacts/ folder in your Render repository."
        )
    bundle = joblib.load(MODEL_FILE)
    return bundle


def get_metrics() -> dict:
    b = _load()
    return {
        "test_metrics":  b.get("test_metrics", {}),
        "model_name":    b.get("model_name", "unknown"),
        "threshold":     b.get("threshold", 0.5),
        "feature_count": len(b.get("raw_feature_columns", [])),
        "feature_names": b.get("raw_feature_columns", []),
    }


# ─── Feature engineering (must mirror the training pipeline exactly) ──────────
def _engineer(raw: dict) -> pd.DataFrame:
    """
    Takes a dict of raw clinical values and returns a DataFrame
    with all engineered features that the model was trained on.
    """
    def _f(k, default=0.0):
        v = raw.get(k)
        try:
            return float(v) if v is not None and v != "" else default
        except (ValueError, TypeError):
            return default

    age      = _f("age", 50)
    sex      = _f("sex", 1)           # 1=Male 0=Female
    cp       = _f("cp", 3)
    trestbps = _f("trestbps", 130)
    chol     = _f("chol", 200) or np.nan   # 0 = missing
    fbs      = _f("fbs", 0)
    restecg  = _f("restecg", 0)
    thalch   = _f("thalch", _f("thalach", 150))   # accept both spellings
    exang    = _f("exang", 0)
    oldpeak  = _f("oldpeak", 0.0)
    slope    = _f("slope", 2)
    ca       = _f("ca", 0)
    thal     = _f("thal", 3)

    trestbps = trestbps if trestbps > 0 else np.nan
    chol     = chol     if (not np.isnan(chol) and chol > 0) else np.nan

    row = {
        "age":       age,  "sex":      sex,  "cp":      cp,
        "trestbps":  trestbps,               "chol":    chol,
        "fbs":       fbs,  "restecg":  restecg,
        "thalch":    thalch,                 "exang":   exang,
        "oldpeak":   oldpeak, "slope":  slope,
        "ca":        ca,   "thal":     thal,
    }

    # Engineered features — same as training
    row["age_x_chol"]        = age      * (chol     if not np.isnan(chol) else 200)
    row["chol_age_ratio"]    = (chol if not np.isnan(chol) else 200) / (age + 1)
    row["age_x_bp"]          = age      * (trestbps if not np.isnan(trestbps) else 130)
    row["exang_x_oldpeak"]   = exang    * oldpeak
    row["hr_reserve_deficit"]= (220 - age) - thalch
    row["hr_reserve_ratio"]  = thalch   / ((220 - age) + 1)
    row["bp_x_hr"]           = (trestbps if not np.isnan(trestbps) else 130) * thalch
    row["oldpeak_x_slope"]   = oldpeak  * slope
    row["ca_x_thal"]         = ca       * thal

    # Return only the columns the model was trained on (in order)
    bundle       = _load()
    expected_cols = bundle.get("raw_feature_columns", list(row.keys()))
    df = pd.DataFrame([row])

    # Add any missing columns as NaN (pipeline imputer handles them)
    for col in expected_cols:
        if col not in df.columns:
            df[col] = np.nan

    return df[expected_cols]


# ─── Map frontend form → clinical features ────────────────────────────────────
def _form_to_clinical(form: dict) -> dict:
    """
    Converts the frontend assessment form fields into UCI clinical feature names.
    Handles both clinician-supplied raw values and lifestyle-based estimates.
    """
    def _int(k, d):   return int(form.get(k) or d)
    def _flt(k, d):   return float(form.get(k) or d)
    def _str(k, d):   return str(form.get(k) or d).lower().strip()

    age  = _int("age", 50)
    sex  = 1 if _str("sex","male") == "male" else 0
    sbp  = _int("sbp", 130)
    chol = _int("totalCholesterol", 200)
    bs   = _int("bloodSugar", 90)
    hr   = _int("heartRate", 70)

    diabetes     = _str("diabetesHistory","no")   == "yes"
    hypertension = _str("hypertension","no")      == "yes"
    prev_cardiac = _str("previousCardiac","no")   == "yes"
    family_hist  = _str("familyHistory","no")     == "yes"
    smoking      = _str("smokingStatus","never")
    activity     = _str("physicalActivity","moderate")
    stress       = _str("stressLevel","moderate")

    risk_pts = (int(diabetes) + int(hypertension)
                + int(smoking == "current") + 0.5*int(smoking == "former")
                + int(family_hist) + int(prev_cardiac)
                + 0.5*int(stress == "high")
                + 0.5*int(activity in ["sedentary","low"]))

    # Use direct values if clinician provided them
    def _direct(key, fallback):
        v = form.get(key)
        return int(v) if v not in (None, "", "null") else fallback

    cp       = _direct("cp",
                4 if prev_cardiac else (2 if hypertension else 3))
    fbs      = int(bs > 120 or diabetes)
    restecg  = _direct("restecg",
                2 if (hypertension and age > 50) else (1 if prev_cardiac else 0))
    mult     = {"sedentary":0.58,"low":0.68,"moderate":0.78,"high":0.88}.get(activity,0.75)
    thalch   = _direct("thalach", min(int((220-age)*mult), 202))
    exang    = _direct("exang",
                int(prev_cardiac or (activity in ["sedentary","low"]
                                     and (hypertension or diabetes))))
    oldpeak_raw = form.get("oldpeak")
    oldpeak  = float(oldpeak_raw) if oldpeak_raw not in (None,"","null") \
               else min(risk_pts * 0.45 + max(0, age-45)*0.03, 6.0)
    slope    = _direct("slope", 1 if oldpeak < 0.5 else (2 if oldpeak < 2 else 3))
    ca       = _direct("ca", min(int(risk_pts*0.55), 3))
    thal_raw = form.get("thal")
    thal     = int(thal_raw) if thal_raw not in (None,"","null") \
               else (7 if (prev_cardiac and family_hist) else (6 if prev_cardiac else 3))

    return {
        "age":age,"sex":sex,"cp":cp,"trestbps":sbp,"chol":chol,
        "fbs":fbs,"restecg":restecg,"thalch":thalch,"exang":exang,
        "oldpeak":oldpeak,"slope":slope,"ca":ca,"thal":thal,
    }


# ─── SHAP-like importance from model coefficients / feature importance ────────
def _top_features(X_df: pd.DataFrame, risk_score: float) -> list:
    """
    Returns top contributing features. For linear models we use
    coefficient × value; for tree models we use feature_importances_.
    """
    bundle = _load()
    model  = bundle["model"]
    result = []

    try:
        pipe = model
        # Get the preprocessed feature names and values
        X_t  = pipe[:-1].transform(X_df)          # everything except last step
        clf  = pipe[-1]

        # Try coefficients (LR)
        if hasattr(clf, "coef_"):
            coefs  = clf.coef_[0]
            n      = min(len(coefs), X_t.shape[1])
            scores = np.abs(coefs[:n] * X_t[0, :n])
            top_idx = np.argsort(scores)[::-1][:7]
            orig_cols = X_df.columns.tolist()
            for i in top_idx:
                col  = orig_cols[i] if i < len(orig_cols) else f"feat_{i}"
                disp = DISPLAY.get(col, col.replace("_"," ").title())
                raw_val = float(X_df.iloc[0, i]) if i < len(orig_cols) else 0.0
                result.append({
                    "name":      disp,
                    "impact":    round(float(scores[i]), 4),
                    "direction": "increases" if coefs[i] > 0 else "decreases",
                    "value":     round(raw_val, 3),
                })
        # Try feature_importances_ (trees)
        elif hasattr(clf, "feature_importances_"):
            fi = clf.feature_importances_
            top_idx = np.argsort(fi)[::-1][:7]
            orig_cols = X_df.columns.tolist()
            for i in top_idx:
                col  = orig_cols[i] if i < len(orig_cols) else f"feat_{i}"
                disp = DISPLAY.get(col, col.replace("_"," ").title())
                raw_val = float(X_df.iloc[0, i]) if i < len(orig_cols) else 0.0
                result.append({
                    "name":      disp,
                    "impact":    round(float(fi[i]), 4),
                    "direction": "increases" if raw_val > float(X_df[col].median() if col in X_df else 0) else "decreases",
                    "value":     round(raw_val, 3),
                })
    except Exception:
        # Fallback: return top raw features by correlation with risk direction
        for col in ["ca","cp","thal","oldpeak","exang","chol","age"]:
            if col in X_df.columns:
                v = float(X_df[col].iloc[0])
                result.append({"name": DISPLAY.get(col, col),
                                "impact": 0.1, "direction":"increases",
                                "value": round(v,3)})
            if len(result) >= 7: break

    result.sort(key=lambda x: x["impact"], reverse=True)
    return result[:7]


# ─── Main inference entry point ───────────────────────────────────────────────
def run_inference(form_data: dict) -> dict:
    from datetime import datetime, timezone

    bundle    = _load()
    model     = bundle["model"]
    threshold = float(bundle.get("threshold", 0.5))

    clinical = _form_to_clinical(form_data)
    X_df     = _engineer(clinical)

    proba      = float(model.predict_proba(X_df)[0, 1])
    risk_score = proba
    risk_level = "High" if proba >= 0.70 else ("Moderate" if proba >= 0.40 else "Low")
    # Adjust label if threshold is custom
    if proba >= threshold and proba < 0.70:
        risk_level = "Moderate"
    elif proba < threshold:
        risk_level = "Low"

    confidence = min(0.99, 0.72 + abs(proba - 0.50) * 0.54)

    try:
        top_features = _top_features(X_df, proba)
    except Exception:
        top_features = []

    return {
        "id":              f"pred_{int(time.time()*1000)}",
        "risk_score":      round(risk_score, 4),
        "risk_level":      risk_level,
        "confidence":      round(confidence, 4),
        "timestamp":       datetime.now(timezone.utc).isoformat(),
        "patient_id":      str(form_data.get("patientId", "PT-UNKNOWN")),
        "top_features":    top_features,
        "recommendations": RECOMMENDATIONS[risk_level],
        "model_version":   MODEL_VER,
        "model_type":      bundle.get("model_name", "ensemble"),
        "data_source":     "Live ML API",
        "metrics": {
            "accuracy":    round(bundle.get("test_metrics",{}).get("accuracy",0)*100, 1),
            "auc":         round(bundle.get("test_metrics",{}).get("auc",0)*100, 1),
            "sensitivity": round(bundle.get("test_metrics",{}).get("sensitivity",0)*100, 1),
            "specificity": round(bundle.get("test_metrics",{}).get("specificity",0)*100, 1),
        },
    }
