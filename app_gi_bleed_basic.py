import os
import json
import warnings
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="AUGIB-SVE In-hospital Mortality Risk",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
META_PATH = os.path.join(BASE_DIR, "final_model_metadata.json")
MODEL_FILES = {
    "ExtraTrees": "model_ExtraTrees.joblib",
    "CatBoost": "model_CatBoost.joblib",
    "EBM": "model_EBM.joblib",
    "GradientBoosting": "model_GradientBoosting.joblib",
}
FEATURE_SPEC_PATH = os.path.join(BASE_DIR, "feature_spec.xlsx")

TITLE_ZH = "基于可解释性机器学习的急性上消化道出血患者住院死亡风险预测模型"
TITLE_EN = "AUGIB-SVE: In-hospital Mortality Risk Prediction for Acute Upper Gastrointestinal Bleeding"
SUBTITLE_ZH = "ICU急性上消化道出血患者早期风险评估"
SUBTITLE_EN = "Early risk assessment for ICU patients with acute upper gastrointestinal bleeding"

FALLBACK_FEATURE_SPEC = [
    {"feature_name": "age", "display_name_en": "Age", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 68.0},
    {"feature_name": "temp", "display_name_en": "Temperature", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 36.8},
    {"feature_name": "hr", "display_name_en": "Heart rate", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 95.0},
    {"feature_name": "resp", "display_name_en": "Respiratory rate", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 20.0},
    {"feature_name": "sbp", "display_name_en": "Systolic blood pressure", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 110.0},
    {"feature_name": "dbp", "display_name_en": "Diastolic blood pressure", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 62.0},
    {"feature_name": "o2sat", "display_name_en": "Oxygen saturation", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 97.0},
    {"feature_name": "urine_output", "display_name_en": "Urine output", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 1200.0},
    {"feature_name": "hgb_min", "display_name_en": "Hemoglobin minimum", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 9.5},
    {"feature_name": "platelets_min", "display_name_en": "Platelets minimum", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 160.0},
    {"feature_name": "bun_max", "display_name_en": "Blood urea nitrogen maximum", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 28.0},
    {"feature_name": "creatinine_max", "display_name_en": "Creatinine maximum", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 1.2},
    {"feature_name": "bilirubin_total_min", "display_name_en": "Total bilirubin minimum", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 0.8},
    {"feature_name": "inr_max", "display_name_en": "INR maximum", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 1.2},
    {"feature_name": "severe_renal_disease", "display_name_en": "Severe renal disease", "data_type": "binary", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 0},
    {"feature_name": "sofa_score", "display_name_en": "SOFA score", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 5.0},
    {"feature_name": "sapsii", "display_name_en": "SAPS II", "data_type": "numeric", "required_for_inference": "yes", "missing_imputation": "median", "example_value": 34.0},
]

DISPLAY_NAME_ZH = {
    "age": "年龄",
    "temp": "体温",
    "hr": "心率",
    "resp": "呼吸频率",
    "sbp": "收缩压",
    "dbp": "舒张压",
    "o2sat": "血氧饱和度",
    "urine_output": "24小时尿量",
    "hgb_min": "最低血红蛋白",
    "platelets_min": "最低血小板计数",
    "bun_max": "最高血尿素氮",
    "creatinine_max": "最高肌酐",
    "bilirubin_total_min": "最低总胆红素",
    "inr_max": "最高 INR",
    "severe_renal_disease": "严重肾病",
    "sofa_score": "SOFA 评分",
    "sapsii": "SAPS II 评分",
}

UNITS = {
    "age": "岁",
    "temp": "°C",
    "hr": "次/分",
    "resp": "次/分",
    "sbp": "mmHg",
    "dbp": "mmHg",
    "o2sat": "%",
    "urine_output": "mL/24h",
    "hgb_min": "g/dL",
    "platelets_min": "×10⁹/L",
    "bun_max": "mg/dL",
    "creatinine_max": "mg/dL",
    "bilirubin_total_min": "mg/dL",
    "inr_max": "",
    "severe_renal_disease": "0/1",
    "sofa_score": "分",
    "sapsii": "分",
}

UNITS_EN = {
    "age": "years",
    "temp": "°C",
    "hr": "beats/min",
    "resp": "breaths/min",
    "sbp": "mmHg",
    "dbp": "mmHg",
    "o2sat": "%",
    "urine_output": "mL/24h",
    "hgb_min": "g/dL",
    "platelets_min": "×10⁹/L",
    "bun_max": "mg/dL",
    "creatinine_max": "mg/dL",
    "bilirubin_total_min": "mg/dL",
    "inr_max": "",
    "severe_renal_disease": "0/1",
    "sofa_score": "points",
    "sapsii": "points",
}

RANGES = {
    "age": (18.0, 100.0),
    "temp": (30.0, 43.0),
    "hr": (20.0, 220.0),
    "resp": (5.0, 60.0),
    "sbp": (40.0, 250.0),
    "dbp": (20.0, 180.0),
    "o2sat": (40.0, 100.0),
    "urine_output": (0.0, 10000.0),
    "hgb_min": (2.0, 20.0),
    "platelets_min": (1.0, 1000.0),
    "bun_max": (1.0, 250.0),
    "creatinine_max": (0.1, 20.0),
    "bilirubin_total_min": (0.0, 40.0),
    "inr_max": (0.5, 15.0),
    "severe_renal_disease": (0, 1),
    "sofa_score": (0.0, 24.0),
    "sapsii": (0.0, 200.0),
}

GROUPS = {
    "zh": {
        "人口学与生命体征": ["age", "temp", "hr", "resp", "sbp", "dbp", "o2sat"],
        "器官功能与实验室": ["urine_output", "hgb_min", "platelets_min", "bun_max", "creatinine_max", "bilirubin_total_min", "inr_max"],
        "基础疾病与严重程度": ["severe_renal_disease", "sofa_score", "sapsii"],
    },
    "en": {
        "Demographics & Vital Signs": ["age", "temp", "hr", "resp", "sbp", "dbp", "o2sat"],
        "Organ Function & Laboratory Data": ["urine_output", "hgb_min", "platelets_min", "bun_max", "creatinine_max", "bilirubin_total_min", "inr_max"],
        "Comorbidity & Severity Scores": ["severe_renal_disease", "sofa_score", "sapsii"],
    }
}

TEXT = {
    "zh": {
        "sidebar_language": "语言",
        "sidebar_model": "模型概况",
        "model": "模型",
        "endpoint": "终点",
        "samples": "样本量",
        "events": "事件数",
        "event_rate": "事件率",
        "features": "输入特征数",
        "threshold": "默认阈值",
        "validation": "验证结果",
        "input_vars": "输入变量",
        "field": "字段",
        "type": "类型",
        "unit": "单位",
        "title": TITLE_ZH,
        "subtitle": SUBTITLE_ZH,
        "endpoint_badge": "研究终点",
        "risk_engine": "风险评估模型",
        "model_summary": "临床风险评分摘要",
        "feature_count": "特征数",
        "cv_auc": "MIMIC-IV内部验证AUROC",
        "case_input": "病例输入",
        "case_note": "录入ICU入院后前24小时内获得的17项预测变量。",
        "predict": "开始预测住院死亡风险",
        "input_preview": "输入预览",
        "prediction": "预测结果",
        "pred_prob": "预测概率",
        "decision": "判定结果",
        "risk_band": "风险分层",
        "high_risk": "住院死亡高风险",
        "low_risk": "住院死亡风险相对较低",
        "prob_note": "输出为住院死亡结局的预测概率。",
        "decision_note": "判定阈值 = {th:.3f}",
        "risk_note": "风险分层基于预测概率与预设阈值。",
        "result_note": "结果解释：当预测概率 ≥ {th:.3f} 时，判定为住院死亡高风险；低于该阈值时，判定为住院死亡风险相对较低。",
        "shap": "个体解释（SHAP）",
        "shap_missing": "当前环境未安装 SHAP，暂无法显示个体解释图。",
        "shap_fail": "SHAP 图生成失败：{err}",
        "fallback": "当前使用内置特征配置运行。",
        "method": "方法学概述",
        "target_desc": "本模型用于估计ICU急性上消化道出血患者本次住院期间发生全因死亡的概率，研究终点为 `hospital_mortality`。",
        "result_desc": "输出值为住院死亡风险概率；当预测概率达到或超过预设阈值时，判定为住院死亡高风险。AUGIB-SVE 为四个冻结基础模型的等权软投票融合。",
        "missing_files": "缺少运行所需文件：final_model_metadata.json 或 AUGIB-SVE 基础模型文件。",
        "yes": "是",
        "no": "否",
        "using_builtin": "当前使用内置特征配置运行。",
        "mini_caption": "Acute upper gastrointestinal bleeding"
    },
    "en": {
        "sidebar_language": "Language",
        "sidebar_model": "Model Summary",
        "model": "Model",
        "endpoint": "Endpoint",
        "samples": "Sample size",
        "events": "Events",
        "event_rate": "Event rate",
        "features": "Number of features",
        "threshold": "Default threshold",
        "validation": "Validation",
        "input_vars": "Input Variables",
        "field": "Field",
        "type": "Type",
        "unit": "Unit",
        "title": TITLE_EN,
        "subtitle": SUBTITLE_EN,
        "endpoint_badge": "Endpoint",
        "risk_engine": "Risk Estimation Model",
        "model_summary": "Clinical Risk Summary",
        "feature_count": "Features",
        "cv_auc": "MIMIC-IV internal-validation AUROC",
        "case_input": "Case Input",
        "case_note": "Enter the 17 predictors obtained within the first 24 hours after ICU admission.",
        "predict": "Run In-hospital Mortality Prediction",
        "input_preview": "Input Preview",
        "prediction": "Prediction Result",
        "pred_prob": "Predicted probability",
        "decision": "Decision",
        "risk_band": "Risk tier",
        "high_risk": "High risk of in-hospital mortality",
        "low_risk": "Relatively lower risk of in-hospital mortality",
        "prob_note": "Output represents the predicted probability of in-hospital death.",
        "decision_note": "Decision threshold = {th:.3f}",
        "risk_note": "Risk tier is determined by the predicted probability and preset threshold.",
        "result_note": "Interpretation: when the predicted probability is ≥ {th:.3f}, the case is classified as high risk for in-hospital mortality.",
        "shap": "Individual Explanation (SHAP)",
        "shap_missing": "SHAP is not installed in the current environment, so the individual explanation plot is unavailable.",
        "shap_fail": "Failed to generate SHAP plot: {err}",
        "fallback": "Running with built-in feature configuration.",
        "method": "Methodological Overview",
        "target_desc": "This model estimates the probability of all-cause in-hospital death in ICU patients with acute upper gastrointestinal bleeding; the study endpoint is `hospital_mortality`.",
        "result_desc": "The output is the predicted probability of in-hospital mortality. When the predicted probability reaches or exceeds the predefined threshold, the case is classified as high risk. AUGIB-SVE is an equal-weight soft-voting ensemble of four frozen base models.",
        "missing_files": "Required files are missing: final_model_metadata.json or AUGIB-SVE base model artifacts.",
        "yes": "Yes",
        "no": "No",
        "using_builtin": "Running with built-in feature configuration.",
        "mini_caption": "Acute upper gastrointestinal bleeding"
    }
}

FEATURE_FALLBACK_USED = False
FEATURE_FALLBACK_REASON = ""

CUSTOM_CSS = """
<style>
:root {
    --ink:#0f172a;
    --muted:#64748b;
    --line:#d9e3ea;
    --bg:#f4f7fb;
    --panel:#ffffff;
    --navy:#123b63;
    --navy-deep:#0b2742;
    --cyan:#5da9c6;
    --cyan-soft:#eaf6fb;
    --sage:#78a889;
    --sage-soft:#edf7f0;
    --amber:#d39a42;
    --amber-soft:#fff7e8;
    --rose:#c45f67;
    --rose-soft:#fff1f3;
    --shadow:0 16px 38px rgba(15,23,42,0.08);
}
html, body, [data-testid="stAppViewContainer"] {background:linear-gradient(180deg,#f6f8fb 0%,#f2f6fb 100%);} 
.block-container {max-width:1440px; padding-top:1rem; padding-bottom:1rem;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#f8fbfd 0%,#eef3f8 100%); border-right:1px solid #dde7ef;}
.header-shell {
    position:relative;
    overflow:hidden;
    background:linear-gradient(135deg,#0d2238 0%, #153f63 46%, #24557e 100%);
    border-radius:30px;
    padding:1.35rem 1.4rem 1.45rem 1.4rem;
    color:#f8fbff;
    box-shadow:var(--shadow);
    margin-bottom:1rem;
}
.header-shell:before {
    content:"";
    position:absolute;
    inset:auto -60px -80px auto;
    width:260px;
    height:260px;
    border-radius:999px;
    background:radial-gradient(circle, rgba(255,255,255,0.18) 0%, rgba(255,255,255,0.03) 56%, rgba(255,255,255,0) 70%);
}
.header-top {
    display:flex;
    justify-content:space-between;
    align-items:flex-start;
    gap:1.2rem;
}
.header-left {flex:1.25; min-width:0;}
.header-kicker {
    display:inline-flex; align-items:center; gap:0.45rem;
    background:rgba(255,255,255,0.10); border:1px solid rgba(255,255,255,0.16);
    border-radius:999px; padding:0.38rem 0.8rem; font-size:0.86rem; font-weight:700;
}
.header-title {margin-top:0.95rem; font-size:2.05rem; line-height:1.25; font-weight:900; letter-spacing:0.01em;}
.header-subtitle {margin-top:0.7rem; max-width:760px; color:rgba(240,247,255,0.83); font-size:1rem; line-height:1.75;}
.header-right {
    width:320px; min-width:280px; border-radius:24px; padding:1rem 1rem 0.95rem 1rem;
    background:linear-gradient(180deg,rgba(255,255,255,0.09) 0%, rgba(255,255,255,0.05) 100%);
    border:1px solid rgba(255,255,255,0.15); backdrop-filter: blur(4px);
}
.header-figure {display:flex; align-items:center; justify-content:space-between; gap:0.8rem;}
.header-figure-emoji {font-size:3rem; line-height:1;}
.header-figure-grid {display:grid; gap:0.55rem; margin-top:0.85rem;}
.tiny-box {
    background:rgba(255,255,255,0.09); border:1px solid rgba(255,255,255,0.12); border-radius:16px;
    padding:0.7rem 0.8rem;
}
.tiny-label {font-size:0.76rem; letter-spacing:0.04em; text-transform:uppercase; color:rgba(240,247,255,0.72); font-weight:700;}
.tiny-value {margin-top:0.18rem; font-size:1.05rem; color:#ffffff; font-weight:900;}
.stats-row {
    display:grid; grid-template-columns:1.2fr 1.05fr 0.95fr 0.95fr; gap:0.8rem; margin-top:1rem;
}
.stat-card {
    background:#ffffff; border:1px solid var(--line); border-radius:22px; padding:1rem 1rem 0.95rem 1rem;
    box-shadow:0 10px 26px rgba(15,23,42,0.05);
}
.stat-card.primary {background:linear-gradient(180deg,#ffffff 0%,#f2f8fd 100%);}
.stat-card.sage {background:linear-gradient(180deg,#ffffff 0%,#f3fbf6 100%);}
.stat-card.amber {background:linear-gradient(180deg,#ffffff 0%,#fff8ee 100%);}
.stat-card.rose {background:linear-gradient(180deg,#ffffff 0%,#fff4f5 100%);}
.stat-label {font-size:0.84rem; color:var(--muted); font-weight:800;}
.stat-value {margin-top:0.35rem; font-size:1.55rem; color:var(--ink); font-weight:900; line-height:1.2;}
.stat-note {margin-top:0.4rem; font-size:0.9rem; color:var(--muted); line-height:1.6;}
.section-title {font-size:1.08rem; font-weight:900; color:var(--ink); margin:0.2rem 0 0.55rem 0;}
.section-note {font-size:0.95rem; color:var(--muted); margin-bottom:0.8rem;}
.panel {
    background:#fff; border:1px solid var(--line); border-radius:22px; padding:1rem 1rem 0.95rem 1rem;
    box-shadow:0 12px 28px rgba(15,23,42,0.04); margin-bottom:1rem;
}
.panel-cyan {background:linear-gradient(180deg,#ffffff 0%,#f4fbff 100%); border-top:5px solid var(--cyan);}
.panel-sage {background:linear-gradient(180deg,#ffffff 0%,#f4fbf6 100%); border-top:5px solid var(--sage);}
.panel-amber {background:linear-gradient(180deg,#ffffff 0%,#fffaf1 100%); border-top:5px solid var(--amber);}
.panel-head {display:flex; align-items:center; gap:0.62rem; margin-bottom:0.8rem;}
.panel-icon {
    width:36px; height:36px; border-radius:12px; display:flex; align-items:center; justify-content:center;
    background:#eef5fb; font-size:1rem;
}
.panel-name {font-size:1rem; font-weight:900; color:var(--ink);}
.metrics-card {
    background:#fff; border:1px solid var(--line); border-radius:20px; padding:1rem; min-height:170px;
    box-shadow:0 10px 24px rgba(15,23,42,0.04);
}
.metrics-card.blue {background:linear-gradient(180deg,#ffffff 0%,#f4f9fd 100%);} 
.metrics-card.gold {background:linear-gradient(180deg,#ffffff 0%,#fff8ef 100%);} 
.metrics-card.rose {background:linear-gradient(180deg,#ffffff 0%,#fff4f6 100%);} 
.metrics-label {font-size:0.92rem; font-weight:800; color:var(--muted); margin-bottom:0.45rem;}
.metrics-value {font-size:2rem; font-weight:900; color:var(--ink); line-height:1.2;}
.metrics-value-small {font-size:1.22rem; font-weight:900; color:var(--ink); line-height:1.42;}
.metrics-note {margin-top:0.55rem; color:var(--muted); font-size:0.9rem; line-height:1.6;}
.badge-low,.badge-mid,.badge-high {display:inline-block; padding:0.45rem 0.82rem; border-radius:999px; font-weight:900; font-size:0.93rem;}
.badge-low {background:#ebfaef; color:#18794e;}
.badge-mid {background:#fff6e6; color:#9a6500;}
.badge-high {background:#fff0f2; color:#b42318;}
.note-box {
    background:linear-gradient(90deg,#eef6fb 0%,#f9fbfd 100%); border-left:4px solid #2b6d9b;
    padding:0.95rem 1rem; border-radius:12px; margin-top:0.85rem; color:#244053;
}
.small-text {font-size:0.88rem; color:var(--muted);}
.table-chip {
    display:inline-flex; align-items:center; gap:0.35rem; background:#eef5fb; border:1px solid #d5e6f1;
    color:#244053; border-radius:999px; padding:0.22rem 0.62rem; font-size:0.8rem; font-weight:800;
}
hr {margin:1rem 0; border:none; border-top:1px solid #e2e8f0;}
div[data-testid="stNumberInput"] input, div[data-testid="stSelectbox"] > div {border-radius:12px !important;}
@media (max-width: 1100px) {
    .header-top {flex-direction:column;}
    .header-right {width:100%;}
    .stats-row {grid-template-columns:1fr 1fr;}
}
@media (max-width: 760px) {
    .stats-row {grid-template-columns:1fr;}
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def get_lang() -> str:
    if "lang" not in st.session_state:
        st.session_state["lang"] = "zh"
    return st.session_state["lang"]


def t(key: str, **kwargs) -> str:
    txt = TEXT[get_lang()][key]
    return txt.format(**kwargs) if kwargs else txt


def zh_name(feature: str) -> str:
    return DISPLAY_NAME_ZH.get(feature, feature)


def en_name(feature: str, spec_map: Dict[str, Dict[str, Any]]) -> str:
    return spec_map.get(feature, {}).get("display_name_en", feature)


def display_name(feature: str, spec_map: Dict[str, Dict[str, Any]]) -> str:
    return zh_name(feature) if get_lang() == "zh" else en_name(feature, spec_map)


def units(feature: str) -> str:
    return UNITS.get(feature, "") if get_lang() == "zh" else UNITS_EN.get(feature, "")


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_feature_spec() -> pd.DataFrame:
    global FEATURE_FALLBACK_USED, FEATURE_FALLBACK_REASON
    FEATURE_FALLBACK_USED = False
    FEATURE_FALLBACK_REASON = ""
    if os.path.exists(FEATURE_SPEC_PATH):
        try:
            return pd.read_excel(FEATURE_SPEC_PATH)
        except Exception as e:
            FEATURE_FALLBACK_USED = True
            FEATURE_FALLBACK_REASON = repr(e)
    else:
        FEATURE_FALLBACK_USED = True
        FEATURE_FALLBACK_REASON = "feature_spec.xlsx not found"
    return pd.DataFrame(FALLBACK_FEATURE_SPEC)


@st.cache_resource(show_spinner=False)
def load_artifacts():
    meta = load_json(META_PATH)
    models = {}
    for name, filename in MODEL_FILES.items():
        artifact = joblib.load(os.path.join(BASE_DIR, filename))
        models[name] = artifact["pipeline"]
    return meta, models


def ensemble_predict_proba(models: Dict[str, Any], X_raw: pd.DataFrame) -> np.ndarray:
    """Return the frozen equal-weight AUGIB-SVE probability."""
    probabilities = [np.asarray(model.predict_proba(X_raw))[:, 1] for model in models.values()]
    return np.mean(np.vstack(probabilities), axis=0)


def get_default_value(spec_row: pd.Series) -> float:
    val = spec_row.get("example_value", np.nan)
    try:
        if pd.isna(val):
            return 0.0
        return float(val)
    except Exception:
        return 0.0


def get_feature_help(feature: str, spec_map: Dict[str, Dict[str, Any]]) -> str:
    en = spec_map[feature].get("display_name_en", feature)
    imp = spec_map[feature].get("missing_imputation", "median")
    req = spec_map[feature].get("required_for_inference", "yes")
    unit = units(feature) or ("无" if get_lang() == "zh" else "None")
    if get_lang() == "zh":
        return f"英文名：{en}；单位：{unit}；是否用于推理：{req}；缺失处理：{imp}。"
    return f"English label: {en}; unit: {unit}; used for inference: {req}; missing value handling: {imp}."


def classify_risk(prob: float, threshold: float) -> Tuple[str, str]:
    if get_lang() == "zh":
        return ("高风险", "badge-high") if prob >= threshold else ("低风险", "badge-low")
    return ("High risk", "badge-high") if prob >= threshold else ("Low risk", "badge-low")


def render_header(meta: Dict[str, Any]):
    model_name = meta.get("model_name", "AUGIB-SVE")
    threshold = float(meta.get("decision_threshold", 0.5))
    internal_auc = float(meta.get("internal_validation_auroc", 0.0))
    n_samples = meta.get("n_samples", "N/A")
    event_rate = float(meta.get("event_rate", 0.0)) * 100
    feature_count = meta.get("feature_count", 17)

    st.markdown(
        f"""
        <div class="header-shell">
            <div class="header-top">
                <div class="header-left">
                    <div class="header-kicker">🩺 {t('risk_engine')}</div>
                    <div class="header-title">{t('title')}</div>
                    <div class="header-subtitle">{t('subtitle')}</div>
                </div>
                <div class="header-right">
                    <div class="header-figure">
                        <div>
                            <div class="tiny-label">{t('model_summary')}</div>
                            <div class="tiny-value">{model_name}</div>
                        </div>
                        <div class="header-figure-emoji">🩸🫀</div>
                    </div>
                    <div class="header-figure-grid">
                        <div class="tiny-box">
                            <div class="tiny-label">{t('endpoint_badge')}</div>
                            <div class="tiny-value">hospital_mortality</div>
                        </div>
                        <div class="tiny-box">
                            <div class="tiny-label">{TEXT[get_lang()]['mini_caption']}</div>
                            <div class="tiny-value">AUGIB / ICU</div>
                        </div>
                    </div>
                </div>
            </div>
            <div class="stats-row">
                <div class="stat-card primary">
                    <div class="stat-label">{t('endpoint_badge')}</div>
                    <div class="stat-value">{ '住院死亡' if get_lang() == 'zh' else 'In-hospital mortality' }</div>
                    <div class="stat-note">{ '模型输出为病例在本次住院期间死亡结局的预测概率。' if get_lang() == 'zh' else 'The model outputs the estimated probability of death during the index hospitalization.' }</div>
                </div>
                <div class="stat-card sage">
                    <div class="stat-label">{t('feature_count')}</div>
                    <div class="stat-value">{feature_count}</div>
                    <div class="stat-note">{ '纳入人口学、生命体征、器官功能与严重程度变量。' if get_lang() == 'zh' else 'Variables include demographics, vital signs, organ function, and severity scores.' }</div>
                </div>
                <div class="stat-card amber">
                    <div class="stat-label">{t('threshold')}</div>
                    <div class="stat-value">{threshold:.3f}</div>
                    <div class="stat-note">{ '用于概率到风险判定的转换。' if get_lang() == 'zh' else 'Used to convert predicted probability into a risk decision.' }</div>
                </div>
                <div class="stat-card rose">
                    <div class="stat-label">{t('cv_auc')}</div>
                    <div class="stat-value">{internal_auc:.3f}</div>
                    <div class="stat-note">MIMIC-IV · {n_samples} cases · {event_rate:.1f}% {'事件率' if get_lang() == 'zh' else 'event rate'}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(meta: Dict[str, Any], feature_df: pd.DataFrame):
    with st.sidebar:
        st.markdown(f"## {t('sidebar_language')}")
        lang_choice = st.radio(
            "Language",
            options=["zh", "en"],
            format_func=lambda x: "中文" if x == "zh" else "English",
            index=0 if get_lang() == "zh" else 1,
            label_visibility="collapsed",
            key="sidebar_lang_choice",
        )
        st.session_state["lang"] = lang_choice

        st.markdown("---")
        st.markdown(f"## {t('sidebar_model')}")
        st.markdown(
            f"""
<div class="small-text">
<b>{t('model')}</b>：{meta.get('model_name', 'AUGIB-SVE')}<br>
<b>{t('endpoint')}</b>：{meta.get('target', 'hospital_mortality')}<br>
<b>{t('samples')}</b>：{meta.get('n_samples', 'N/A')}<br>
<b>{t('events')}</b>：{meta.get('event_count', 'N/A')}<br>
<b>{t('event_rate')}</b>：{float(meta.get('event_rate', 0.0))*100:.1f}%<br>
<b>{t('features')}</b>：{meta.get('feature_count', 'N/A')}<br>
<b>{t('threshold')}</b>：{float(meta.get('decision_threshold', 0.5)):.3f}
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown("---")
        st.markdown(f"## {t('validation')}")
        internal_auc = float(meta.get("internal_validation_auroc", 0.0))
        eicu_auc = float(meta.get("eicu_external_validation_auroc", 0.0))
        hainan_auc = float(meta.get("hainan_external_validation_auroc", 0.0))
        if get_lang() == "zh":
            validation_html = f"""
<div class="small-text">
<b>MIMIC-IV（内部验证）</b><br>
AUROC = <b>{internal_auc:.3f}</b><br><br>
<b>eICU（外部验证）</b><br>
AUROC = <b>{eicu_auc:.3f}</b><br><br>
<b>海南队列（外部验证）</b><br>
AUROC = <b>{hainan_auc:.3f}</b>
</div>
"""
        else:
            validation_html = f"""
<div class="small-text">
<b>MIMIC-IV (internal validation)</b><br>
AUROC = <b>{internal_auc:.3f}</b><br><br>
<b>eICU (external validation)</b><br>
AUROC = <b>{eicu_auc:.3f}</b><br><br>
<b>Hainan cohort (external validation)</b><br>
AUROC = <b>{hainan_auc:.3f}</b>
</div>
"""
        st.markdown(validation_html, unsafe_allow_html=True)
        st.markdown("---")
        if FEATURE_FALLBACK_USED:
            st.caption(t("using_builtin"))
        table = []
        spec_map = feature_df.set_index("feature_name").to_dict(orient="index")
        for _, row in feature_df.iterrows():
            f = row["feature_name"]
            table.append({
                t("field"): f,
                t("type"): row.get("data_type", ""),
                t("unit"): units(f),
                "变量" if get_lang() == "zh" else "Variable": display_name(f, spec_map),
            })
        st.markdown(f"## {t('input_vars')}")
        st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)


def input_widget(feature: str, spec_map: Dict[str, Dict[str, Any]]):
    row = spec_map[feature]
    unit = units(feature)
    label = f"{display_name(feature, spec_map)}" + (f" [{unit}]" if unit else "")
    default = get_default_value(pd.Series(row))

    if row.get("data_type") == "binary" or feature == "severe_renal_disease":
        return st.selectbox(
            label,
            options=[0, 1],
            index=1 if int(round(default)) == 1 else 0,
            format_func=lambda x: t("yes") if x == 1 else t("no"),
            help=get_feature_help(feature, spec_map),
            key=f"input_{feature}",
        )

    lo, hi = RANGES.get(feature, (0.0, 999999.0))
    integer_like = feature in ["age", "hr", "resp", "sbp", "dbp", "urine_output", "platelets_min", "sofa_score", "sapsii"]
    step = 1.0 if integer_like else 0.1
    fmt = "%.0f" if integer_like else "%.2f"
    safe_default = min(max(float(default), float(lo)), float(hi))

    return st.number_input(
        label,
        min_value=float(lo),
        max_value=float(hi),
        value=float(safe_default),
        step=float(step),
        format=fmt,
        help=get_feature_help(feature, spec_map),
        key=f"input_{feature}",
    )


def render_form(feature_df: pd.DataFrame) -> Dict[str, Any]:
    st.markdown(f"<div class='section-title'>{t('case_input')}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='section-note'>{t('case_note')}</div>", unsafe_allow_html=True)

    spec_map = feature_df.set_index("feature_name").to_dict(orient="index")
    user_inputs: Dict[str, Any] = {}
    group_labels = list(GROUPS[get_lang()].keys())
    group_values = list(GROUPS[get_lang()].values())
    style_map = [
        ("panel panel-cyan", "🫁"),
        ("panel panel-sage", "🧪"),
        ("panel panel-amber", "📋"),
    ]
    cols = st.columns(3, gap="large")
    for col, group_name, features, style in zip(cols, group_labels, group_values, style_map):
        css_class, icon = style
        with col:
            st.markdown(
                f"<div class='{css_class}'><div class='panel-head'><div class='panel-icon'>{icon}</div><div class='panel-name'>{group_name}</div></div></div>",
                unsafe_allow_html=True,
            )
            for feat in features:
                user_inputs[feat] = input_widget(feat, spec_map)
    return user_inputs


def build_input_df(user_inputs: Dict[str, Any], feature_order: List[str]) -> pd.DataFrame:
    row = {}
    for feat in feature_order:
        val = user_inputs[feat]
        row[feat] = int(val) if feat == "severe_renal_disease" else float(val)
    return pd.DataFrame([row], columns=feature_order)


def explain_with_shap(model_pipeline, X_raw: pd.DataFrame):
    if not SHAP_AVAILABLE:
        return None, t("shap_missing")
    try:
        imputer = model_pipeline.named_steps["imputer"]
        model = model_pipeline.named_steps["model"]
        X_trans = imputer.transform(X_raw)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_trans)

        if isinstance(shap_values, list):
            values = np.asarray(shap_values[-1])[0]
        else:
            arr = np.asarray(shap_values)
            if arr.ndim == 3:
                values = arr[0, :, -1]
            elif arr.ndim == 2:
                values = arr[0]
            else:
                values = arr.reshape(-1)

        expected_value = explainer.expected_value
        if isinstance(expected_value, (list, np.ndarray)):
            base_value = float(np.array(expected_value).reshape(-1)[-1])
        else:
            base_value = float(expected_value)

        explanation = shap.Explanation(
            values=values,
            base_values=base_value,
            data=X_raw.iloc[0].values,
            feature_names=X_raw.columns.tolist(),
        )

        plt.close("all")
        shap.plots.waterfall(explanation, max_display=17, show=False)
        fig = plt.gcf()
        fig.set_size_inches(9.0, 6.2)
        try:
            fig.subplots_adjust(left=0.34, right=0.92, top=0.96, bottom=0.10)
        except Exception:
            pass
        return fig, None
    except Exception as e:
        return None, t("shap_fail", err=repr(e))


def render_result(prob: float, threshold: float):
    risk_text, risk_css = classify_risk(prob, threshold)
    pred_text = t("high_risk") if prob >= threshold else t("low_risk")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            f"""
            <div class="metrics-card blue">
                <div class="metrics-label">{t('pred_prob')}</div>
                <div class="metrics-value">{prob*100:.2f}%</div>
                <div class="metrics-note">{t('prob_note')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""
            <div class="metrics-card gold">
                <div class="metrics-label">{t('decision')}</div>
                <div class="metrics-value-small">{pred_text}</div>
                <div class="metrics-note">{t('decision_note', th=threshold)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            f"""
            <div class="metrics-card rose">
                <div class="metrics-label">{t('risk_band')}</div>
                <div style="margin-top:0.3rem;"><span class="{risk_css}">{risk_text}</span></div>
                <div class="metrics-note">{t('risk_note')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.progress(float(np.clip(prob, 0.0, 1.0)))
    st.markdown(
        f"<div class='note-box'><b>{'结果解释' if get_lang() == 'zh' else 'Interpretation'}：</b>{t('result_note', th=threshold)}</div>",
        unsafe_allow_html=True,
    )


def render_preview(df: pd.DataFrame, spec_map: Dict[str, Dict[str, Any]]):
    preview = pd.DataFrame({
        "中文名称" if get_lang() == "zh" else "Variable": [display_name(c, spec_map) for c in df.columns],
        t("field"): df.columns,
        "数值" if get_lang() == "zh" else "Value": df.iloc[0].values,
        t("unit"): [units(c) for c in df.columns],
    })
    st.dataframe(preview, use_container_width=True, hide_index=True)


def main():
    model_paths = [os.path.join(BASE_DIR, filename) for filename in MODEL_FILES.values()]
    if not (os.path.exists(META_PATH) and all(os.path.exists(path) for path in model_paths)):
        st.error(t("missing_files"))
        st.stop()

    meta, model = load_artifacts()
    feature_df = load_feature_spec()
    render_sidebar(meta, feature_df)
    render_header(meta)

    spec_map = feature_df.set_index("feature_name").to_dict(orient="index")
    user_inputs = render_form(feature_df)
    st.markdown("---")
    run = st.button(t("predict"), type="primary", use_container_width=True)

    if run:
        X_raw = build_input_df(user_inputs, meta["feature_order"])

        st.markdown(f"<div class='section-title'>{t('input_preview')}</div>", unsafe_allow_html=True)
        render_preview(X_raw, spec_map)

        prob = float(ensemble_predict_proba(model, X_raw)[0])
        threshold = float(meta.get("decision_threshold", 0.5))

        st.markdown(f"<div class='section-title'>{t('prediction')}</div>", unsafe_allow_html=True)
        render_result(prob, threshold)

    with st.expander(t("method"), expanded=False):
        st.markdown(
            f"""
**{'预测目标' if get_lang() == 'zh' else 'Prediction Target'}**  
{t('target_desc')}

**{'模型信息' if get_lang() == 'zh' else 'Model Information'}**  
- {t('model')}：`{meta.get('model_name', 'AUGIB-SVE')}`
- {t('features')}：`{meta.get('feature_count', '17')}`
- {t('samples')}：`{meta.get('n_samples', 'N/A')}`
- {t('events')}：`{meta.get('event_count', 'N/A')}`
- {t('event_rate')}：`{float(meta.get('event_rate', 0.0))*100:.2f}%`
- {t('cv_auc')}：`{float(meta.get('internal_validation_auroc', 0.0)):.3f}`

**{'结果解释' if get_lang() == 'zh' else 'Interpretation'}**  
{t('result_desc')}
"""
        )


if __name__ == "__main__":
    main()
