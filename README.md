# AUGIB Risk

Streamlit app for predicting in-hospital mortality risk in patients with gastrointestinal bleeding using an explainable Random Forest model.

## Main File

`app_gi_bleed_basic.py`

## Core Files

- `app_gi_bleed_basic.py`: Streamlit web application.
- `final_model_RandomForest.pkl`: trained Random Forest model artifact.
- `final_model_metadata.json`: model metadata and feature order.
- `feature_spec.xlsx`: feature specification used by the app.
- `requirements.txt`: Python dependencies for Streamlit Cloud.
- `.streamlit/config.toml`: Streamlit runtime configuration.

## Local Run

```bash
pip install -r requirements.txt
streamlit run app_gi_bleed_basic.py
```

## Streamlit Cloud Deployment

- Repository: `HealthAILab/AUGIB-Risk`
- Branch: `main`
- Main file path: `app_gi_bleed_basic.py`
- Advanced settings: Python version `3.11`

The app includes SHAP-based individual explanation. The `shap` package is pinned in `requirements.txt` and should not be removed unless the SHAP feature is intentionally disabled.
