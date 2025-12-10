# hack2025 — Anomaly Detection POC (Streaming)

This repo contains a Binder-ready **streaming anomaly detection** POC using synthetic data. It detects **spikes** and **large variances** and populates a **dashboard** in real time.

## Launch in Binder
- **JupyterLab notebook**: `notebook.ipynb` and `duplicate_anomalies.ipynb`
- **Streaming Dashboard (Streamlit)**: open `streaming_anomaly_poc.ipynb` and run the last two sections OR run directly:
  - Visit **/proxy/8503/** after starting the app from the notebook.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streaming_dashboard.py --server.port 8503
```

## What it demonstrates
- Synthetic **stream generator** (trend + seasonality + noise + spikes + variance shifts)
- Online detectors: **Rolling Z-score**, **EWMA variance monitor**, **CUSUM mean shift**, and buffered **Isolation Forest**
- **Real-time dashboard** with counts, charts, and table of recent anomalies
- Optional **Teams webhook** alerts (Adaptive Card) when thresholds are exceeded
