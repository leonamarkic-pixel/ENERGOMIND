# SmartLoad24 — AI/HPC demo for 24h household load forecasting

This is a minimal Streamlit app + Python backend that:
- generates synthetic hourly consumption data for a household,
- trains a quick baseline (naive) and XGBoost model,
- makes a 24h-ahead forecast,
- detects peaks,
- proposes simple load-shift recommendations (EV, bojler, veš mašina),
- shows results in a simple dashboard.

## Quick start

1) Create a virtual env (recommended)
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

2) Install requirements
```bash
pip install -r requirements.txt
```

3) Run the app
```bash
streamlit run app.py
```

The app will open in your browser at http://localhost:8501

## Project layout
```
smartload24/
  app.py
  requirements.txt
  src/
    data_gen.py
    peaks.py
    recommender.py
    models/
      baseline.py
```

## Notes
- Defaults to synthetic data for one year (hourly). You can later replace with your CSV.
- The XGBoost model uses simple lag features + calendar + temperature.
- Recommendations are rule-based and demonstrate the logic; feel free to upgrade with LP (cvxpy/pulp).
