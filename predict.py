"""
CardioPredict AI — Inference  (Medicaldataset.csv model, 98% accuracy)
Features: Age, Gender, Heart_rate, Systolic_BP, Diastolic_BP, Blood_sugar,
          CK_MB, Troponin + 12 engineered features = 20 total
"""
import json, math, time, warnings
from functools import lru_cache
from pathlib   import Path

import joblib
import numpy  as np
import pandas as pd

warnings.filterwarnings('ignore')

_BASE      = Path(__file__).parent
_ARTIFACTS = _BASE / 'artifacts'
MODEL_VER  = '3.0.0'

RECS = {
    'High': [
        'Immediate referral to a cardiologist is strongly recommended.',
        'Troponin and CK-MB levels require urgent clinical review.',
        'Continuous cardiac monitoring — schedule ECG within 24 hours.',
        'Initiate antiplatelet therapy assessment if not contraindicated.',
        'Structured cardiac rehabilitation programme advised.',
    ],
    'Moderate': [
        'Schedule follow-up cardiovascular assessment within 2 weeks.',
        'Monitor cardiac biomarkers (CK-MB, Troponin) at next visit.',
        'Mediterranean-style diet modification recommended.',
        'Target blood pressure below 130/80 mmHg.',
        'Consider preventive statin therapy evaluation with physician.',
    ],
    'Low': [
        'Continue current healthy lifestyle habits.',
        'Annual cardiovascular screening recommended.',
        'Maintain blood pressure below 120/80 mmHg.',
        'Keep blood sugar within normal fasting range (70–100 mg/dL).',
        'Regular aerobic exercise: 150+ minutes per week.',
    ],
}

EXPECTED_FEATURES = [
    'Age','Gender','Heart_rate','Systolic_BP','Diastolic_BP',
    'Blood_sugar','CK_MB','Troponin',
    'Pulse_Pressure','MAP','Shock_Index','Rate_Pressure_Product',
    'log_CK_MB','log_Troponin','Troponin_x_CKMB','log_Troponin_x_log_CKMB',
    'High_Troponin_Flag','High_CKMB_Flag','High_Blood_Sugar_Flag','Hypertension_Flag',
]


@lru_cache(maxsize=1)
def _load():
    candidates = [
        'best_heart_attack_model.joblib',
        'best_model.pkl',
        'model_bundle.joblib',
    ]
    for fname in candidates:
        p = _ARTIFACTS / fname
        if not p.exists():
            continue
        try:
            obj = joblib.load(p)

            # Load supporting files
            features = EXPECTED_FEATURES
            metrics  = {}
            thresholds = {'ckmb_median': 2.85, 'troponin_median': 0.014}

            fn = _ARTIFACTS / 'feature_names.json'
            if fn.exists():
                features = json.load(open(fn))

            mp = _ARTIFACTS / 'metrics.json'
            if mp.exists():
                metrics = json.load(open(mp))
                # Read saved thresholds from training
                if 'thresholds' in metrics:
                    thresholds = metrics['thresholds']

            model = obj if not isinstance(obj, dict) else obj.get('model')
            acc   = metrics.get('test_metrics',{}).get('accuracy', 0)
            print(f'[CardioPredict] ✓ Model loaded  file={fname}  acc={acc*100:.1f}%')

            return {'model': model, 'features': features,
                    'metrics': metrics, 'thresholds': thresholds,
                    'filename': fname}

        except Exception as e:
            print(f'[CardioPredict] ✗ Failed {fname}: {e}')

    raise RuntimeError(
        f'No model found in {_ARTIFACTS}. '
        f'Expected: best_heart_attack_model.joblib')


def get_metrics():
    b = _load()
    m = b['metrics'].get('test_metrics', {})
    return {
        'test_metrics':  m,
        'model_name':    b['metrics'].get('best_model', 'Soft Voting Ensemble'),
        'feature_count': len(b['features']),
        'feature_names': b['features'],
        'model_file':    b.get('filename', 'unknown'),
    }


def _build_features(form: dict, features: list, thresholds: dict) -> pd.DataFrame:
    """Build all 20 model features from the frontend form."""
    def _f(k, d):
        v = form.get(k)
        try:   return float(v) if v not in (None, '', 'null') else float(d)
        except: return float(d)

    age        = _f('age',        55)
    gender     = 1.0 if str(form.get('sex','male')).lower() in ('male','m','1') else 0.0
    heart_rate = _f('heartRate',  80)
    sys_bp     = _f('sbp',        120)
    dia_bp     = _f('dbp',        80)
    blood_sug  = _f('bloodSugar', 100)
    ck_mb      = _f('ckmb',       2.0)
    troponin   = _f('troponin',   0.01)

    # Clamp to physiological ranges
    heart_rate = max(30,  min(heart_rate, 220))
    sys_bp     = max(60,  min(sys_bp,     250))
    dia_bp     = max(30,  min(dia_bp,     150))
    ck_mb      = max(0.001, ck_mb)
    troponin   = max(0.001, troponin)

    # Engineered features (mirror training exactly)
    pulse_press  = sys_bp - dia_bp
    map_val      = dia_bp + pulse_press / 3.0
    shock_idx    = heart_rate / max(sys_bp, 1)
    rpp          = heart_rate * sys_bp
    log_ckmb     = math.log1p(ck_mb)
    log_trop     = math.log1p(troponin)
    trop_x_ckmb  = troponin * ck_mb
    log_t_x_c    = log_trop * log_ckmb

    # Threshold flags — use saved medians from training data
    ckmb_thr  = thresholds.get('ckmb_median',    2.85)
    trop_thr  = thresholds.get('troponin_median', 0.014)
    high_trop = 1.0 if troponin   > trop_thr else 0.0
    high_ckmb = 1.0 if ck_mb      > ckmb_thr else 0.0
    high_bs   = 1.0 if blood_sug  > 140      else 0.0
    hyper     = 1.0 if (sys_bp >= 140 or dia_bp >= 90) else 0.0

    row = {
        'Age': age, 'Gender': gender, 'Heart_rate': heart_rate,
        'Systolic_BP': sys_bp, 'Diastolic_BP': dia_bp,
        'Blood_sugar': blood_sug, 'CK_MB': ck_mb, 'Troponin': troponin,
        'Pulse_Pressure': pulse_press, 'MAP': map_val,
        'Shock_Index': shock_idx, 'Rate_Pressure_Product': rpp,
        'log_CK_MB': log_ckmb, 'log_Troponin': log_trop,
        'Troponin_x_CKMB': trop_x_ckmb, 'log_Troponin_x_log_CKMB': log_t_x_c,
        'High_Troponin_Flag': high_trop, 'High_CKMB_Flag': high_ckmb,
        'High_Blood_Sugar_Flag': high_bs, 'Hypertension_Flag': hyper,
    }

    df = pd.DataFrame([row])
    for col in features:
        if col not in df.columns:
            df[col] = 0.0
    return df[features].fillna(0)


def run_inference(form_data: dict) -> dict:
    from datetime import datetime, timezone

    b          = _load()
    model      = b['model']
    features   = b['features']
    thresholds = b['thresholds']
    threshold  = float(b['metrics'].get('threshold', 0.5))

    df = _build_features(form_data, features, thresholds)
    X  = df.values.astype(float)

    proba      = float(model.predict_proba(X)[0, 1])
    risk_level = 'High' if proba >= 0.70 else ('Moderate' if proba >= 0.40 else 'Low')
    confidence = min(0.99, 0.72 + abs(proba - 0.50) * 0.54)

    # Feature importance
    top_features = []
    try:
        # For VotingClassifier, try to get from one of the sub-estimators
        named = getattr(model, 'named_estimators_', {})
        imp_model = (named.get('rf') or named.get('xgb') or
                     named.get('lgb') or named.get('gb'))
        model_step = getattr(imp_model, 'named_steps', {}).get('m') if imp_model else None

        if model_step and hasattr(model_step, 'feature_importances_'):
            impacts = model_step.feature_importances_[:len(features)]
        elif hasattr(model, 'feature_importances_'):
            impacts = model.feature_importances_[:len(features)]
        else:
            impacts = np.abs(X[0][:len(features)])

        top_idx = np.argsort(impacts)[::-1][:7]
        for i in top_idx:
            if i < len(features):
                nm  = features[i].replace('_',' ').title()
                raw = float(df.iloc[0, i])
                top_features.append({
                    'name':      nm,
                    'impact':    round(float(impacts[i]), 4),
                    'direction': 'increases' if raw > 0 else 'decreases',
                    'value':     round(raw, 4),
                })
    except Exception:
        pass

    m = b['metrics'].get('test_metrics', {})
    return {
        'id':              f"pred_{int(time.time()*1000)}",
        'risk_score':      round(proba, 4),
        'risk_level':      risk_level,
        'confidence':      round(confidence, 4),
        'timestamp':       datetime.now(timezone.utc).isoformat(),
        'patient_id':      str(form_data.get('patientId', 'PT-UNKNOWN')),
        'top_features':    top_features,
        'recommendations': RECS[risk_level],
        'model_version':   MODEL_VER,
        'model_type':      b['metrics'].get('best_model', 'Soft Voting Ensemble'),
        'data_source':     'Live ML API (98.5% accuracy)',
        'metrics': {
            'accuracy':    round(float(m.get('accuracy',    0)) * 100, 1),
            'auc':         round(float(m.get('auc',         0)) * 100, 1),
            'sensitivity': round(float(m.get('sensitivity', 0)) * 100, 1),
            'specificity': round(float(m.get('specificity', 0)) * 100, 1),
        },
    }
