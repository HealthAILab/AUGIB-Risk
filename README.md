# AUGIB Risk

Streamlit app for predicting all-cause in-hospital mortality risk in ICU patients with acute upper gastrointestinal bleeding (AUGIB), using the frozen AUGIB Soft-Voting Ensemble (AUGIB-SVE).

## Main File

`app_gi_bleed_basic.py`

## Core Files

- `app_gi_bleed_basic.py`: Streamlit web application.
- `model_ExtraTrees.joblib`, `model_CatBoost.joblib`, `model_EBM.joblib`, and `model_GradientBoosting.joblib`: frozen AUGIB-SVE members combined by equal-weight probability averaging.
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

The deployment threshold is the frozen MIMIC-IV $≥24$-h development out-of-fold Youden threshold (0.277640). The final model achieved AUROCs of 0.847 in MIMIC-IV internal validation, 0.837 in eICU external validation, and 0.848 in Hainan external validation. The published model-interpretation figures are maintained with the analysis code and are not recomputed by the online calculator.
