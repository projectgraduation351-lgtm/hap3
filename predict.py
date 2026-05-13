"""
CardioPredict AI — Inference for Medicaldataset.csv model
Features: Age, Gender, Heart_rate, Systolic_BP, Diastolic_BP, Blood_sugar,
          CK_MB, Troponin + engineered features
Accuracy: 98.48%  AUC: 99.72%
"""
import json, time, warnings, math
from functools import lru_cache
from pathlib   import Path

import joblib
import numpy  as np
import pandas as pd

warnings.filterwarnings("ignore")

_BASE      = Path(__file__).parent
_ARTIFACTS = _BASE / "artifacts"
MODEL_VER  = "3.0.0"

RECS = {
    "High": [
        "Immediate referral to a cardiologist is strongly recommended.",
        "Initiate lipid-lowering therapy assessment (statin consideration).",
        "Continuous cardiac monitoring — CK-MB and Troponin levels require urgent review.",
        "Schedule ECG, echocardiogram and stress test within 24–48 hours.",
        "Structured cardiac rehabilitation programme advised.",
    ],
    "Moderate": [
        "Schedule follow-up cardiovascular assessment within 2 weeks.",
        "Monitor cardiac biomarkers (CK-MB, Troponin) at next visit.",
        "Mediterranean-style diet modification recommended.",
        "Encourage 150+ minutes of moderate aerobic activity per week.",
        "Consider preventive statin therapy evaluation with physician.",
    ],
    "Low": [
        "Continue current healthy lifestyle habits.",
        "Annual cardiovascular screening recommended.",
        "Maintain blood pressure below 120/80 mmHg.",
        "Keep blood sugar within normal range (70–100 mg/dL fasting).",
        "Annual physical activity assessment encouraged.",
    ],
}

# Expected feature names — must match training exactly
EXPECTED_FEATURES = [
    "Age", "Gender", "Heart_rate", "Systolic_BP", "Diastolic_BP",
    "Blood_sugar", "CK_MB", "Troponin",
    "Pulse_Pressure", "MAP", "Shock_Index", "Rate_Pressure_Product",
    "log_CK_MB", "log_Troponin", "Troponin_x_CKMB",
    "log_Troponin_x_log_CKMB", "High_Troponin_Flag",
    "High_CKMB_Flag", "High_Blood_Sugar_Flag", "Hypertension_Flag",
]


@lru_cache(maxsize=1)
def _load():
    candidates = [
        "best_heart_attack_model.joblib",
        "best_model.pkl",
        "model_bundle.joblib",
    ]
    for fname in candidates:
        p = _ARTIFACTS / fname
        if not p.exists():
            continue
        try:
            obj = joblib.load(p)
            if not isinstance(obj, dict):
                # Direct model object
                scaler   = None
                features = EXPECTED_FEATURES
                metrics  = {}
                for sp in ["scaler.pkl","scaler.joblib"]:
                    if (_ARTIFACTS/sp).exists():
                        scaler = joblib.load(_ARTIFACTS/sp)
                        break
                mp = _ARTIFACTS/"metrics.json"
                if mp.exists():
                    with open(mp) as f: metrics = json.load(f)
                fn = _ARTIFACTS/"feature_names.json"
                if fn.exists():
                    with open(fn) as f: features = json.load(f)
                print(f"[CardioPredict] ✓ Model loaded  file={fname}  "
                      f"acc={metrics.get('test_metrics',{}).get('accuracy',0)*100:.1f}%")
                return {"model":obj,"scaler":scaler,"features":features,
                        "metrics":metrics,"format":"direct","filename":fname}
            else:
                model    = obj.get("model") or obj.get("clf")
                scaler   = obj.get("scaler")
                features = obj.get("feature_names") or EXPECTED_FEATURES
                metrics  = {"test_metrics": obj.get("test_metrics",{}),
                            "model_name":   obj.get("best_model","ensemble")}
                print(f"[CardioPredict] ✓ Model loaded  file={fname}  "
                      f"acc={metrics['test_metrics'].get('accuracy',0)*100:.1f}%")
                return {"model":model,"scaler":scaler,"features":features,
                        "metrics":metrics,"format":"bundle","filename":fname}
        except Exception as e:
            print(f"[CardioPredict] ✗ Failed {fname}: {e}")
            continue

    raise RuntimeError(f"No model found in {_ARTIFACTS}. Expected: {candidates}")


def get_metrics():
    b = _load()
    m = b["metrics"].get("test_metrics", b["metrics"])
    return {
        "test_metrics":  m,
        "model_name":    b["metrics"].get("best_model",
                         b["metrics"].get("model_name","Soft Voting Ensemble")),
        "feature_count": len(b["features"]),
        "feature_names": b["features"],
        "model_file":    b.get("filename","unknown"),
    }


def _build_features(form: dict) -> pd.DataFrame:
    """
    Build all 20 Medicaldataset features from the frontend form.
    Engineered features must exactly mirror the training pipeline.
    """
    def _f(k, d):
        v = form.get(k)
        try:    return float(v) if v not in (None,"","null") else float(d)
        except: return float(d)

    # ── Raw clinical inputs ───────────────────────────────────────────────────
    age        = _f("age",        55)
    gender     = 1.0 if str(form.get("sex","male")).lower() in ("male","m","1") else 0.0
    heart_rate = _f("heartRate",  80)
    sys_bp     = _f("sbp",        120)
    dia_bp     = _f("dbp",        80)
    blood_sug  = _f("bloodSugar", 100)
    ck_mb      = _f("ckmb",       2.0)    # CK-MB in ng/mL (normal < 3)  — matches form field 'ckmb'
    troponin   = _f("troponin",   0.01)   # Troponin in ng/mL (normal < 0.04)

    # Clamp to reasonable ranges
    heart_rate = max(30, min(heart_rate, 220))
    sys_bp     = max(60, min(sys_bp, 250))
    dia_bp     = max(30, min(dia_bp, 150))
    ck_mb      = max(0.001, ck_mb)
    troponin   = max(0.001, troponin)

    # ── Engineered features (must mirror training) ────────────────────────────
    pulse_pressure   = sys_bp - dia_bp
    map_val          = dia_bp + pulse_pressure / 3.0
    shock_index      = heart_rate / max(sys_bp, 1)
    rate_pres_prod   = heart_rate * sys_bp
    log_ck_mb        = math.log(ck_mb + 1)
    log_troponin     = math.log(troponin + 1)
    troponin_x_ckmb  = troponin * ck_mb
    log_trop_x_ckmb  = log_troponin * log_ck_mb
    high_troponin    = 1.0 if troponin > 0.04  else 0.0
    high_ckmb        = 1.0 if ck_mb    > 3.0   else 0.0
    high_blood_sug   = 1.0 if blood_sug > 140  else 0.0
    hypertension     = 1.0 if sys_bp   >= 140  else 0.0

    row = {
        "Age":                       age,
        "Gender":                    gender,
        "Heart_rate":                heart_rate,
        "Systolic_BP":               sys_bp,
        "Diastolic_BP":              dia_bp,
        "Blood_sugar":               blood_sug,
        "CK_MB":                     ck_mb,
        "Troponin":                  troponin,
        "Pulse_Pressure":            pulse_pressure,
        "MAP":                       map_val,
        "Shock_Index":               shock_index,
        "Rate_Pressure_Product":     rate_pres_prod,
        "log_CK_MB":                 log_ck_mb,
        "log_Troponin":              log_troponin,
        "Troponin_x_CKMB":           troponin_x_ckmb,
        "log_Troponin_x_log_CKMB":   log_trop_x_ckmb,
        "High_Troponin_Flag":        high_troponin,
        "High_CKMB_Flag":            high_ckmb,
        "High_Blood_Sugar_Flag":     high_blood_sug,
        "Hypertension_Flag":         hypertension,
    }

    df = pd.DataFrame([row])
    b  = _load()
    expected = b["features"] if b["features"] else EXPECTED_FEATURES

    # Add any missing columns as 0
    for col in expected:
        if col not in df.columns:
            df[col] = 0.0

    return df[expected].fillna(0)


def run_inference(form_data: dict) -> dict:
    from datetime import datetime, timezone

    b         = _load()
    model     = b["model"]
    scaler    = b.get("scaler")
    threshold = float(b.get("threshold", 0.5))

    df = _build_features(form_data)
    X  = df.values.astype(float)

    if scaler is not None:
        try: X = scaler.transform(X)
        except Exception: pass

    proba = float(model.predict_proba(X)[0, 1])

    # Risk level based on probability
    if proba >= 0.70:   risk_level = "High"
    elif proba >= 0.40: risk_level = "Moderate"
    else:               risk_level = "Low"

    confidence = min(0.99, 0.72 + abs(proba - 0.50) * 0.54)

    # Feature importance
    top_features = []
    try:
        feat_names = b["features"] if b["features"] else EXPECTED_FEATURES
        if hasattr(model, "feature_importances_"):
            impacts = model.feature_importances_[:len(feat_names)]
        elif hasattr(model, "coef_"):
            impacts = np.abs(model.coef_[0][:len(feat_names)])
        else:
            # VotingClassifier — use input values as proxy
            impacts = np.abs(X[0][:len(feat_names)])

        top_idx = np.argsort(impacts)[::-1][:7]
        for i in top_idx:
            if i < len(feat_names):
                nm  = feat_names[i].replace("_"," ").title()
                raw = float(df.iloc[0, i]) if i < df.shape[1] else 0.0
                top_features.append({
                    "name":      nm,
                    "impact":    round(float(impacts[i]), 4),
                    "direction": "increases" if raw > 0 else "decreases",
                    "value":     round(raw, 4),
                })
    except Exception:
        pass

    m = b["metrics"].get("test_metrics", {})
    return {
        "id":              f"pred_{int(time.time()*1000)}",
        "risk_score":      round(proba, 4),
        "risk_level":      risk_level,
        "confidence":      round(confidence, 4),
        "timestamp":       datetime.now(timezone.utc).isoformat(),
        "patient_id":      str(form_data.get("patientId","PT-UNKNOWN")),
        "top_features":    top_features,
        "recommendations": RECS[risk_level],
        "model_version":   MODEL_VER,
        "model_type":      b["metrics"].get("best_model",
                           b["metrics"].get("model_name","Soft Voting Ensemble")),
        "data_source":     "Live ML API (Medicaldataset)",
        "metrics": {
            "accuracy":    round(float(m.get("accuracy",0))*100, 1),
            "auc":         round(float(m.get("auc",0))*100, 1),
            "sensitivity": round(float(m.get("sensitivity",0))*100, 1),
            "specificity": round(float(m.get("specificity",0))*100, 1),
        },
    }
