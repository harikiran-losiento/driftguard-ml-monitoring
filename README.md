# 🛡️ DriftGuard — ML Model Monitoring & Drift Detection

Hi, I’m Hari Kiran Mannava 👋

Most students build a model and stop there. I built DriftGuard for the part interviewers actually respect: **what happens after deployment?** DriftGuard detects data drift with Population Stability Index (PSI) and Kolmogorov–Smirnov tests, scores drift severity, and recommends retraining before model quality silently drops.

## ✨ Features
- PSI + KS drift detection per feature
- Missingness tracking: a feature that suddenly arrives 20% null is flagged even if the surviving values look unchanged
- Schema-drift tracking: a dropped column is critical (and the surviving features are still scored, instead of the report crashing); a new column is reported and escalates to `MONITOR`; a renamed column shows up as one missing + one extra
- Constant and low-cardinality features (flags, counts) handled correctly — a flag that flips from always-1 to always-2 is critical drift, not PSI 0
- Drift severity report (stable / warning / critical)
- Retraining recommendation engine
- Streamlit dashboard + CLI demo
- Reproducible benchmark with injected drift

## 🧮 How severity is decided
- PSI < 0.1 → stable, 0.1–0.25 → warning, > 0.25 → critical (the conventional PSI bands)
- A missing-rate change of 5+ percentage points escalates to at least warning; 15+ points is critical
- A column missing from the current data is critical; a new column alone escalates to `MONITOR` (the pipeline changed, but the model's features did not)
- Overall action: any critical feature → `RETRAIN`, any warning or new column → `MONITOR`, otherwise `NO_ACTION`

## 🚀 Demo
```bash
pip install -r requirements.txt
python demo.py
python evaluate.py
streamlit run app.py
python -m pytest tests/   # needs pytest installed
```

## 📊 Results
Synthetic benchmark (seeded, in `evaluate.py`) with drift injected into 2 of 6 features: **detection recall = 1.00, false positives = 0, recommended action = RETRAIN**. Full PSI/KS/missingness report is in `results/metrics.json`.

## ⚠️ Limitations
- Numeric features only for now; categorical drift (e.g. chi-square / Jensen–Shannon) is not implemented yet
- PSI thresholds are rules of thumb, not calibrated per model — a real deployment should tune them against labelled performance drops
- The benchmark is synthetic demo data, not production traffic
