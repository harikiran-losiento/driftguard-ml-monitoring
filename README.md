# 🛡️ DriftGuard — ML Model Monitoring & Drift Detection

Hi, I’m Hari Kiran Mannava 👋

Most students build a model and stop there. I built DriftGuard for the part interviewers actually respect: **what happens after deployment?** DriftGuard detects data drift with Population Stability Index (PSI) and Kolmogorov–Smirnov tests, scores drift severity, and recommends retraining before model quality silently drops.

## ✨ Features
- PSI + KS drift detection per feature
- Drift severity report (stable / warning / critical)
- Retraining recommendation engine
- Streamlit dashboard + CLI demo
- Reproducible benchmark with injected drift

## 🚀 Demo
```bash
pip install -r requirements.txt
python demo.py
python evaluate.py
streamlit run app.py
```

## 📊 Results
Benchmark with drift injected into 2 of 6 features: **detection recall = 1.00, false positives = 0, recommended action = RETRAIN**. Full PSI/KS report is in `results/metrics.json`.
