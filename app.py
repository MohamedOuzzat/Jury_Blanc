import os
import sys
import json
import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from sklearn.preprocessing import label_binarize


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Mental Health AI",
    page_icon="🧠",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.modelisation import DEFAULT_BEST_INFO, DEFAULT_BEST_PARAMS, train_best_model

MODEL_PATH = os.path.join(BASE_DIR, "models", "Best", "best_model.joblib")
JSON_PATH = os.path.join(BASE_DIR, "models", "Best", "best_model.json")
X_TEST_PATH = os.path.join(BASE_DIR, "data", "X_test.csv")
Y_TEST_PATH = os.path.join(BASE_DIR, "data", "y_test.csv")
X_TRAIN_PATH = os.path.join(BASE_DIR, "data", "X_train.csv")
Y_TRAIN_PATH = os.path.join(BASE_DIR, "data", "y_train.csv")

LABELS = {0: "Low", 1: "Medium", 2: "High"}

CLASS_IDS = [0, 1, 2]
CLASS_NAMES = ["Low", "Medium", "High"]


# ==========================================
# 2. SIDEBAR NAVIGATION (created first so the theme can be chosen)
# ==========================================

with st.sidebar:

    st.markdown(
        '<div class="side-brand"><div class="logo">🧠</div>'
        '<div><div class="name">MindScope</div><div class="sub">Student wellbeing AI</div></div></div>',
        unsafe_allow_html=True
    )

    st.divider()

    page_choice = st.radio(
        "Choose a page",
        ["📊  Model Performance", "🔍  Test New Data"],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("Appearance")

    appearance = st.radio(
        "Appearance",
        ["Auto", "Light", "Dark"],
        horizontal=True,
        label_visibility="collapsed",
        help="Auto follows the Streamlit theme. Change it if the colors look wrong."
    )

page = "Model Performance" if "Performance" in page_choice else "Test New Data"


# ==========================================
# 3. THEME DETECTION (light / dark)
# ==========================================

def detect_dark():
    """Return True when Streamlit is running with the dark theme."""
    try:
        return st.context.theme.type == "dark"      # Streamlit 1.46+
    except Exception:
        pass
    try:
        return st.get_option("theme.base") == "dark"
    except Exception:
        return False


if appearance == "Dark":
    DARK_MODE = True
elif appearance == "Light":
    DARK_MODE = False
else:
    DARK_MODE = detect_dark()

LIGHT = {
    "bg": "#F4F7FB", "glow1": "rgba(31,181,168,.16)", "glow2": "rgba(79,70,229,.13)",
    "card": "#FFFFFF", "border": "#E6EBF3", "divider": "#E3E8F2",
    "heading": "#14183F", "text": "#1E2347", "label": "#2B3262", "muted": "#6B7399",
    "shadow": "rgba(20,24,63,.07)", "track": "#EDF1F8",
    "tabbg": "#E9EEF7", "tabtext": "#4B5480", "tabactive": "#FFFFFF",
    "discbg": "#FFF8EA", "discborder": "#F7DFAE", "disctext": "#6B4E12",
    "inputbg": "#F7F9FD",
}

DARK = {
    "bg": "#0D1030", "glow1": "rgba(31,181,168,.18)", "glow2": "rgba(99,102,241,.24)",
    "card": "#171B45", "border": "#272D69", "divider": "#272D69",
    "heading": "#F1F4FF", "text": "#E8ECFF", "label": "#C9D1F5", "muted": "#98A3D6",
    "shadow": "rgba(0,0,0,.35)", "track": "#262C66",
    "tabbg": "#171B45", "tabtext": "#98A3D6", "tabactive": "#2A3180",
    "discbg": "#2B2410", "discborder": "#5C4A1A", "disctext": "#F6D48A",
    "inputbg": "#10143A",
}

T = DARK if DARK_MODE else LIGHT

NAVY = "#14183F"
INDIGO = "#818CF8" if DARK_MODE else "#4F46E5"
TEAL = "#1FB5A8"
AMBER = "#F2A33A"
CORAL = "#E5484D"
INK = T["text"]
MUTED = T["muted"]

RISK_COLORS = {"Low": "#22A67A", "Medium": AMBER, "High": CORAL}

RISK_INFO = {
    "Low": ("🟢", "Low risk", "The profile shows protective habits and few warning signs."),
    "Medium": ("🟡", "Medium risk", "Some factors deserve attention. Early support can make a difference."),
    "High": ("🔴", "High risk", "Several risk factors are present. A professional check-in is recommended."),
}

if DARK_MODE:
    HEAT_CMAP = LinearSegmentedColormap.from_list(
        "mind_dark", ["#171B45", "#1F4F7A", TEAL, "#7CF2E0"]
    )
else:
    HEAT_CMAP = LinearSegmentedColormap.from_list(
        "mind_light", ["#FFFFFF", "#CFF3EF", TEAL, "#1B3A7A", NAVY]
    )

plt.rcParams.update({
    "font.family": "sans-serif",
    "figure.facecolor": T["card"],
    "axes.facecolor": T["card"],
    "savefig.facecolor": T["card"],
    "axes.edgecolor": T["border"],
    "axes.labelcolor": T["text"],
    "axes.titlecolor": T["text"],
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "text.color": T["text"],
    "xtick.color": T["muted"],
    "ytick.color": T["muted"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": T["track"],
    "grid.linewidth": 1,
    "legend.frameon": False,
    "legend.labelcolor": T["text"],
})


# ==========================================
# 4. CSS (colors come from variables, so both themes work)
# ==========================================

ROOT_VARS = ":root{" + "".join(f"--{k}:{v};" for k, v in T.items()) + "}"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Manrope:wght@400;500;600;700;800&display=swap');

__ROOT__

html, body, .stApp, [class*="st-"], button, input, select, textarea {
    font-family: 'Manrope', sans-serif;
}

.stApp {
    background:
        radial-gradient(900px 420px at 92% -8%, var(--glow1), transparent 60%),
        radial-gradient(800px 380px at -8% 6%, var(--glow2), transparent 60%),
        var(--bg);
}
[data-testid="stHeader"] { background: transparent; }

.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px; }

h1, h2, h3, h4 {
    font-family: 'Fraunces', serif !important;
    color: var(--heading) !important;
    letter-spacing: -0.01em;
}

/* ---------- Sidebar (always dark, readable in both themes) ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(185deg, #14183F 0%, #1E2A66 55%, #145C73 100%);
    border-right: none;
}
[data-testid="stSidebar"] * { color: #E8ECFF !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.15); }

[data-testid="stSidebar"] [role="radiogroup"] { gap: .45rem; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    background: rgba(255,255,255,.07);
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 14px;
    padding: .55rem .9rem;
    transition: all .2s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,.15); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, #1FB5A8, #4F46E5);
    border-color: transparent;
    box-shadow: 0 8px 22px rgba(31,181,168,.35);
}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }

.side-brand { display:flex; align-items:center; gap:.7rem; margin-bottom:.4rem; }
.side-brand .logo {
    width: 42px; height: 42px; border-radius: 13px;
    background: linear-gradient(135deg, #1FB5A8, #4F46E5);
    display:flex; align-items:center; justify-content:center; font-size: 1.4rem;
    box-shadow: 0 8px 20px rgba(0,0,0,.25);
}
.side-brand .name { font-family:'Fraunces',serif; font-size:1.2rem; font-weight:700; line-height:1.1; }
.side-brand .sub  { font-size:.75rem; color:#A9B4E6 !important; }

.side-card {
    background: rgba(255,255,255,.08);
    border: 1px solid rgba(255,255,255,.14);
    border-radius: 16px;
    padding: 1rem 1.1rem;
    margin-top:.5rem;
}
.side-card .k { font-size:.75rem; color:#A9B4E6 !important; }
.side-card .v { font-size:1.05rem; font-weight:700; margin-bottom:.7rem; }
.side-card .v.big { font-family:'Fraunces',serif; font-size:1.8rem; color:#5EEAD4 !important; margin-bottom:0; }

/* ---------- Hero (same in both themes) ---------- */
.hero {
    position: relative; overflow: hidden;
    border-radius: 26px;
    padding: 2.4rem 2.6rem;
    margin-bottom: 1.6rem;
    background:
        radial-gradient(420px 260px at 88% 20%, rgba(94,234,212,.55), transparent 65%),
        radial-gradient(380px 260px at 70% 110%, rgba(129,140,248,.55), transparent 65%),
        linear-gradient(120deg, #14183F 0%, #27348B 55%, #1B7F95 100%);
    box-shadow: 0 24px 50px rgba(20,24,63,.28);
}
.hero::after {
    content:""; position:absolute; right:-60px; top:-60px; width:260px; height:260px; border-radius:50%;
    border: 38px solid rgba(255,255,255,.07);
}
.hero::before {
    content:""; position:absolute; right:150px; bottom:-90px; width:200px; height:200px; border-radius:50%;
    border: 26px solid rgba(255,255,255,.06);
}
.hero h1 { color:#FFFFFF !important; font-size: 2.5rem; margin: 0 0 .5rem 0; font-weight:700; }
.hero p { color:#D7DDFB !important; font-size:1.05rem; max-width: 640px; margin:0; line-height:1.6; }
.hero .chips { margin-top:1.2rem; display:flex; gap:.6rem; flex-wrap:wrap; position:relative; z-index:2; }
.hero .chip {
    background: rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.22); color:#FFFFFF;
    padding:.35rem .85rem; border-radius:999px; font-size:.82rem; font-weight:600;
}

/* ---------- Section titles ---------- */
.sec { display:flex; align-items:center; gap:.8rem; margin: 1.6rem 0 .9rem 0; }
.sec .bar { width:6px; height:30px; border-radius:6px; background: linear-gradient(180deg, #1FB5A8, #4F46E5); }
.sec .t { font-family:'Fraunces',serif; font-size:1.45rem; font-weight:700; color:var(--heading); line-height:1.1; }
.sec .s { font-size:.88rem; color:var(--muted); margin-top:2px; }

/* ---------- KPI cards ---------- */
.kpi {
    background:var(--card); border-radius:20px; padding:1.2rem 1.3rem;
    border: 1px solid var(--border); border-top: 5px solid var(--c);
    box-shadow: 0 14px 34px var(--shadow);
    display:flex; flex-direction:column; gap:.25rem;
}
.kpi .l { font-size:.85rem; font-weight:600; color:var(--muted); }
.kpi .v { font-family:'Fraunces',serif; font-size:2.3rem; font-weight:700; color: var(--c); line-height:1.1; }

/* ---------- Charts and tables ---------- */
[data-testid="stPyplot"], [data-testid="stImage"] {
    background:var(--card); border-radius:20px; padding:1rem;
    border:1px solid var(--border); box-shadow: 0 14px 34px var(--shadow);
}
[data-testid="stDataFrame"] {
    border-radius:16px; overflow:hidden; border:1px solid var(--border);
    box-shadow: 0 10px 26px var(--shadow);
}
hr { border-color: var(--divider) !important; }

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] {
    gap:.5rem; background:var(--tabbg); padding:.35rem; border-radius:16px; width:fit-content;
}
.stTabs [data-baseweb="tab"] {
    height:auto; padding:.6rem 1.3rem; border-radius:12px; font-weight:700; color:var(--tabtext);
}
.stTabs [aria-selected="true"] {
    background:var(--tabactive); color:var(--heading); box-shadow: 0 6px 16px var(--shadow);
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }

/* ---------- Forms ---------- */
[data-testid="stForm"] {
    background:var(--card); border-radius:24px; padding:1.8rem 2rem;
    border:1px solid var(--border); box-shadow: 0 18px 44px var(--shadow);
}
.group-title {
    display:flex; align-items:center; gap:.6rem;
    font-family:'Fraunces',serif; font-weight:700; font-size:1.2rem; color:var(--heading); margin: .4rem 0 .6rem 0;
}
.group-title .ic {
    width:34px; height:34px; border-radius:11px; display:flex; align-items:center; justify-content:center;
    background: linear-gradient(135deg, rgba(31,181,168,.25), rgba(79,70,229,.25));
}
.main [data-testid="stWidgetLabel"] p, .main label { font-weight:600 !important; color:var(--label) !important; }

/* ---------- Inputs follow the chosen appearance ---------- */
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div {
    background: var(--inputbg) !important;
    border-color: var(--border) !important;
    border-radius: 12px !important;
}
[data-baseweb="input"] input, [data-baseweb="select"] * { color: var(--text) !important; }
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {
    border-color: #1FB5A8 !important;
    box-shadow: 0 0 0 3px rgba(31,181,168,.25);
}
[data-testid="stFileUploaderDropzone"] {
    background: var(--card); border: 2px dashed var(--border); border-radius: 18px;
}

.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
    border: none; border-radius: 14px; padding: .8rem 1.4rem; font-weight:700; font-size:1rem;
    background: linear-gradient(100deg, #1FB5A8 0%, #4F46E5 100%);
    box-shadow: 0 12px 26px rgba(79,70,229,.30);
    transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button *, .stFormSubmitButton > button *, .stDownloadButton > button * { color:#FFFFFF !important; }
.stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px); box-shadow: 0 16px 32px rgba(79,70,229,.38);
}
.stButton > button:focus-visible, .stFormSubmitButton > button:focus-visible {
    outline: 3px solid rgba(31,181,168,.5); outline-offset: 2px;
}

/* ---------- Result card ---------- */
.result {
    border-radius: 26px; padding: 2rem 2.2rem; position:relative; overflow:hidden;
    background: linear-gradient(130deg, var(--c1), var(--c2));
    box-shadow: 0 22px 46px var(--sh);
}
.result, .result * { color:#FFFFFF !important; }
.result::after {
    content:""; position:absolute; right:-50px; top:-50px; width:220px; height:220px; border-radius:50%;
    border:34px solid rgba(255,255,255,.14);
}
.result .em { font-size:2.6rem; }
.result .lvl { font-family:'Fraunces',serif; font-size:2.4rem; font-weight:700; line-height:1.1; margin:.2rem 0 .4rem 0; }
.result .msg { font-size:1.02rem; max-width:560px; line-height:1.55; }
.result .scale { position:relative; height:10px; border-radius:999px; margin-top:1.4rem;
    max-width:560px; background:rgba(255,255,255,.28); }
.result .pin { position:absolute; top:50%; width:22px; height:22px; border-radius:50%;
    background:#FFFFFF; transform:translate(-50%,-50%); box-shadow:0 2px 8px rgba(0,0,0,.3); }
.result .scale-l { display:flex; max-width:560px; margin-top:.5rem; font-size:.78rem; }
.result .scale-l span { flex:1; text-align:center; }

/* ---------- Probability bars ---------- */
.probs { background:var(--card); border-radius:22px; padding:1.4rem 1.6rem; border:1px solid var(--border); box-shadow: 0 14px 34px var(--shadow); }
.prow { display:flex; align-items:center; gap:1rem; margin:.7rem 0; }
.prow .n { width:80px; font-weight:700; color:var(--label); }
.prow .track { flex:1; height:16px; background:var(--track); border-radius:999px; overflow:hidden; }
.prow .fill { height:100%; border-radius:999px; }
.prow .p { width:64px; text-align:right; font-weight:800; font-family:'Fraunces',serif; font-size:1.1rem; }

/* ---------- Disclaimer ---------- */
.disclaimer {
    display:flex; gap:.9rem; align-items:flex-start;
    background:var(--discbg); border:1px solid var(--discborder); border-left:6px solid #F2A33A;
    border-radius:16px; padding:1rem 1.3rem; color:var(--disctext); font-size:.92rem; line-height:1.55;
}
.disclaimer b, .disclaimer div { color:var(--disctext); }

@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
""".replace("__ROOT__", ROOT_VARS)

st.markdown(CSS, unsafe_allow_html=True)


def section(title, subtitle=""):
    sub = f'<div class="s">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="sec"><div class="bar"></div><div><div class="t">{title}</div>{sub}</div></div>',
        unsafe_allow_html=True
    )


def group_title(icon, title):
    st.markdown(
        f'<div class="group-title"><div class="ic">{icon}</div>{title}</div>',
        unsafe_allow_html=True
    )


def kpi(col, label, value, color):
    col.markdown(
        f'<div class="kpi" style="--c:{color}"><span class="l">{label}</span>'
        f'<span class="v">{value}</span></div>',
        unsafe_allow_html=True
    )


def result_card(risk):
    emoji, title, message = RISK_INFO[risk]
    palettes = {
        "Low": ("#16A073", "#1FC7A0", "rgba(22,160,115,.35)"),
        "Medium": ("#E8890C", "#F6B84A", "rgba(232,137,12,.35)"),
        "High": ("#D6313A", "#F0686E", "rgba(214,49,58,.35)"),
    }
    c1, c2, sh = palettes[risk]
    pos = {"Low": 16.7, "Medium": 50, "High": 83.3}[risk]
    st.markdown(
        f'<div class="result" style="--c1:{c1};--c2:{c2};--sh:{sh}">'
        f'<div class="em">{emoji}</div><div class="lvl">{title}</div>'
        f'<div class="msg">{message}</div>'
        f'<div class="scale"><div class="pin" style="left:{pos}%"></div></div>'
        f'<div class="scale-l"><span>Low</span><span>Medium</span><span>High</span></div>'
        f'</div>',
        unsafe_allow_html=True
    )


def probability_bars(names, probs):
    rows = ""
    for name, p in zip(names, probs):
        color = RISK_COLORS.get(name, INDIGO)
        rows += (
            f'<div class="prow"><div class="n">{name}</div>'
            f'<div class="track"><div class="fill" style="width:{p * 100:.1f}%;background:{color}"></div></div>'
            f'<div class="p" style="color:{color}">{p:.0%}</div></div>'
        )
    st.markdown(f'<div class="probs">{rows}</div>', unsafe_allow_html=True)


# ==========================================
# 5. LOAD MODEL AND DATA
# ==========================================

@st.cache_resource
def load_or_train_model(model_path, x_train_path, y_train_path, params_json):
    params = json.loads(params_json)

    if os.path.isfile(model_path):
        try:
            return joblib.load(model_path), True
        except Exception as exc:
            st.warning(f"Saved model could not be loaded ({exc}). Training a replacement.")

    X_train = pd.read_csv(x_train_path)
    y_train = pd.read_csv(y_train_path).squeeze("columns")
    return train_best_model(X_train, y_train, params), False


@st.cache_data
def load_test_data(x_path, y_path):
    X_test = pd.read_csv(x_path)
    y_test = pd.read_csv(y_path).squeeze("columns")
    return X_test, y_test


@st.cache_data
def load_model_info(path):
    if os.path.exists(path):
        try:
            with open(path, "r") as file:
                return {**DEFAULT_BEST_INFO, **json.load(file)}
        except Exception:
            pass
    return dict(DEFAULT_BEST_INFO)


# ==========================================
# 6. HERO + LOAD APPLICATION
# ==========================================

st.markdown(
    '<div class="hero">'
    '<h1>🧠 Student Mental Health Prediction</h1>'
    '<p>Estimate a student\'s mental health risk from lifestyle and academic habits, '
    'and see how well the model performs on held-out data.</p>'
    '<div class="chips"><span class="chip">Machine Learning</span>'
    '<span class="chip">Airflow pipeline</span><span class="chip">Streamlit app</span></div>'
    '</div>',
    unsafe_allow_html=True
)

required_files = [X_TEST_PATH, Y_TEST_PATH, X_TRAIN_PATH, Y_TRAIN_PATH]

missing_files = [path for path in required_files if not os.path.isfile(path)]

if missing_files:
    st.error("Some required files are missing:")
    for path in missing_files:
        st.write(path)
    st.stop()

try:
    model_info = load_model_info(JSON_PATH)
    params = model_info.get("best_params")
    if model_info.get("best_model") != "SVC" or not isinstance(params, dict):
        params = DEFAULT_BEST_PARAMS

    X_test, y_test = load_test_data(X_TEST_PATH, Y_TEST_PATH)
    model, used_saved_model = load_or_train_model(
        MODEL_PATH,
        X_TRAIN_PATH,
        Y_TRAIN_PATH,
        json.dumps(params, sort_keys=True),
    )
    if not used_saved_model:
        st.info("Saved model unavailable; trained an equivalent SVC from the project data.")
        model_info = {**model_info, "best_model": "SVC"}
except Exception as e:
    st.error(f"Loading error: {e}")
    st.stop()

best_model_name = model_info.get("best_model", "Best Model")

st.sidebar.markdown(
    f'<div class="side-card"><div class="k">Best model</div>'
    f'<div class="v">{best_model_name}</div>'
    f'<div class="k">CV F1 macro</div>'
    f'<div class="v big">{model_info.get("best_cv_f1_macro", 0):.2%}</div></div>',
    unsafe_allow_html=True
)


# ==========================================
# 7. MODEL PERFORMANCE
# ==========================================

if page == "Model Performance":

    section("Model performance", "Computed on the saved test dataset")

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    col1, col2, col3, col4 = st.columns(4)

    kpi(col1, "Accuracy", f"{accuracy:.2%}", INDIGO)
    kpi(col2, "Precision", f"{precision:.2%}", TEAL)
    kpi(col3, "Recall", f"{recall:.2%}", AMBER)
    kpi(col4, "F1 Macro", f"{f1:.2%}", CORAL)

    section("Airflow vs Streamlit", "Both pipelines should give the same scores")

    comparison_df = pd.DataFrame({
        "Metric": ["Accuracy", "F1 Macro"],
        "Airflow": [
            model_info.get("test_accuracy", 0),
            model_info.get("test_f1_macro", 0)
        ],
        "Streamlit": [accuracy, f1]
    })

    comparison_df["Status"] = [
        "✅ Match" if abs(a - s) < 0.005 else "⚠️ Differs"
        for a, s in zip(comparison_df["Airflow"], comparison_df["Streamlit"])
    ]

    st.dataframe(
        comparison_df.style.format({"Airflow": "{:.2%}", "Streamlit": "{:.2%}"}),
        use_container_width=True,
        hide_index=True
    )

    left, right = st.columns(2, gap="large")

    with left:

        section("Confusion matrix", "Where the model gets it right or wrong")

        fig, ax = plt.subplots(figsize=(7, 5.4))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            y_pred,
            labels=CLASS_IDS,
            display_labels=CLASS_NAMES,
            cmap=HEAT_CMAP,
            ax=ax,
            colorbar=False
        )

        ax.grid(False)
        ax.set_title("Confusion Matrix - " + best_model_name)

        st.pyplot(fig)
        plt.close(fig)

    with right:

        section("ROC curve", "One curve per risk level")

        if hasattr(model, "predict_proba"):

            y_proba = model.predict_proba(X_test)
            y_test_bin = label_binarize(y_test, classes=model.classes_)

            fig, ax = plt.subplots(figsize=(7, 5.4))

            for i, class_label in enumerate(model.classes_):

                name = LABELS.get(int(class_label), str(class_label))

                roc_display = RocCurveDisplay.from_predictions(
                    y_test_bin[:, i],
                    y_proba[:, i],
                    name=name,
                    ax=ax
                )
                roc_display.line_.set_color(RISK_COLORS.get(name, INDIGO))
                roc_display.line_.set_linewidth(2.8)

            ax.plot([0, 1], [0, 1], "--", color=MUTED, label="Random Classifier")
            ax.set_title("ROC Curve - " + best_model_name)
            ax.legend(loc="lower right")

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.info("ROC Curve requires a model supporting predict_proba().")

    section("Classification report", "Precision, recall and F1 for each risk level")

    report = classification_report(
        y_test,
        y_pred,
        labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()
    report_df["support"] = report_df["support"].astype(int)

    st.dataframe(
        report_df.style
        .background_gradient(
            cmap=HEAT_CMAP,
            subset=["precision", "recall", "f1-score"],
            vmin=0,
            vmax=1.6 if not DARK_MODE else 1.1
        )
        .format({
            "precision": "{:.2%}",
            "recall": "{:.2%}",
            "f1-score": "{:.2%}",
            "support": "{:.0f}"
        }),
        use_container_width=True
    )

    section("Performance by class")

    class_df = report_df.loc[CLASS_NAMES, ["precision", "recall", "f1-score"]]

    fig, ax = plt.subplots(figsize=(10, 4.2))

    x = range(len(CLASS_NAMES))
    width = 0.26
    metric_colors = {"precision": INDIGO, "recall": TEAL, "f1-score": AMBER}

    for k, metric in enumerate(class_df.columns):
        bars = ax.bar(
            [i + (k - 1) * width for i in x],
            class_df[metric].values,
            width=width * 0.92,
            label=metric.capitalize(),
            color=metric_colors[metric]
        )
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{bar.get_height():.0%}",
                ha="center",
                fontsize=9,
                color=INK
            )

    ax.set_xticks(list(x))
    ax.set_xticklabels(CLASS_NAMES, fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14))

    st.pyplot(fig)
    plt.close(fig)

    st.caption("All performance metrics are calculated using the saved test dataset.")


# ==========================================
# 8. TEST NEW DATA
# ==========================================

elif page == "Test New Data":

    section("Test the model on new data", "Enter one student by hand or upload a full file")

    tab1, tab2 = st.tabs(["✍️  Manual input", "📁  Upload CSV"])

    expected_columns = list(X_test.columns)

    # ======================================
    # OPTION 1: MANUAL INPUT
    # ======================================

    with tab1:

        st.write("Fill in the student information to predict the mental health risk.")

        with st.form("student_form"):

            group_title("👤", "Personal information")

            col1, col2, col3 = st.columns(3)

            with col1:
                age = st.number_input("Age", min_value=1, max_value=100, value=21)

            with col2:
                year = st.number_input("Year of Study", min_value=1, max_value=10, value=2)

            with col3:
                gender = st.selectbox("Gender", ["Male", "Female"])

            col1, col2 = st.columns(2)

            with col1:
                part_time_job = st.selectbox("Part-Time Job", ["Yes", "No"])

            with col2:
                previous_history = st.selectbox(
                    "Previous Mental Health History", ["Yes", "No"]
                )

            st.divider()

            group_title("🎓", "Academic information")

            col1, col2 = st.columns(2)

            with col1:
                study_hours = st.number_input("Study Hours Per Week", min_value=0.0, value=25.0)
                gpa = st.number_input("GPA", min_value=0.0, value=3.0)

            with col2:
                attendance = st.number_input(
                    "Attendance Rate", min_value=0.0, max_value=100.0, value=85.0
                )
                financial_stress = st.number_input("Financial Stress", min_value=0, value=5)

            family_support = st.number_input("Family Support", min_value=0, value=5)

            st.divider()

            group_title("🏃", "Lifestyle information")

            col1, col2 = st.columns(2)

            with col1:
                sleep = st.number_input("Sleep Hours", min_value=0.0, value=7.0)
                social_media = st.number_input("Social Media Hours", min_value=0.0, value=3.0)
                physical_activity = st.selectbox(
                    "Physical Activity", ["Low", "Moderate", "High"]
                )

            with col2:
                screen_time = st.number_input("Screen Time Hours", min_value=0.0, value=6.0)
                diet_quality = st.selectbox("Diet Quality", ["Poor", "Average", "Good"])

            st.write("")

            submitted = st.form_submit_button(
                "🔮 Predict Mental Health Risk",
                use_container_width=True
            )

        if submitted:

            new_data = pd.DataFrame([{
                "Age": age,
                "Year_of_Study": year,
                "Sleep_Hours": sleep,
                "Study_Hours_Per_Week": study_hours,
                "GPA": gpa,
                "Social_Media_Hours": social_media,
                "Screen_Time_Hours": screen_time,
                "Financial_Stress": financial_stress,
                "Family_Support": family_support,
                "Attendance_Rate": attendance,
                "Gender": gender,
                "Part_Time_Job": part_time_job,
                "Previous_Mental_Health_History": previous_history,
                "Physical_Activity": physical_activity,
                "Diet_Quality": diet_quality
            }])

            missing_columns = [
                col for col in expected_columns if col not in new_data.columns
            ]

            if missing_columns:

                st.error(f"Missing features: {missing_columns}")

            elif social_media > screen_time:

                st.error("Social Media Hours cannot be greater than Screen Time Hours.")

            else:

                try:

                    new_data = new_data[expected_columns]

                    predictions = model.predict(new_data)

                    predicted_risk = LABELS.get(int(predictions[0]), str(predictions[0]))

                    section("Prediction result")

                    res_col, prob_col = st.columns([1.1, 1], gap="large")

                    with res_col:
                        if predicted_risk in RISK_INFO:
                            result_card(predicted_risk)
                        else:
                            st.info(f"Predicted risk: {predicted_risk}")

                    with prob_col:
                        if hasattr(model, "predict_proba"):
                            probabilities = model.predict_proba(new_data)[0]
                            names = [LABELS.get(int(c), str(c)) for c in model.classes_]
                            probability_bars(names, probabilities)

                    section("Student information")

                    results = new_data.copy()
                    results["Predicted_Risk"] = predicted_risk

                    st.dataframe(results, use_container_width=True)

                except Exception as e:

                    st.error(f"Prediction error: {e}")

    # ======================================
    # OPTION 2: CSV UPLOAD
    # ======================================

    with tab2:

        st.write("Upload a CSV file containing multiple student records.")

        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

        if uploaded_file is not None:

            try:

                new_data = pd.read_csv(uploaded_file)

                new_data = new_data.drop(columns=["Mental_Health_Risk"], errors="ignore")

                missing_columns = [
                    col for col in expected_columns if col not in new_data.columns
                ]

                extra_columns = [
                    col for col in new_data.columns if col not in expected_columns
                ]

                if missing_columns:

                    st.error(f"Missing features: {missing_columns}")

                else:

                    if extra_columns:
                        st.warning(f"Extra columns will be ignored: {extra_columns}")

                    new_data = new_data[expected_columns]

                    section("Uploaded data", f"{len(new_data):,} students")

                    st.dataframe(new_data, use_container_width=True)

                    if st.button("🔮 Predict All Students", use_container_width=True):

                        predictions = model.predict(new_data)

                        results = new_data.copy()

                        results["Predicted_Risk"] = [
                            LABELS.get(int(pred), str(pred)) for pred in predictions
                        ]

                        section("Prediction results")

                        distribution = (
                            results["Predicted_Risk"]
                            .value_counts()
                            .reindex(CLASS_NAMES, fill_value=0)
                        )

                        c1, c2, c3 = st.columns(3)
                        kpi(c1, "🟢 Low risk", f"{distribution['Low']:,}", RISK_COLORS["Low"])
                        kpi(c2, "🟡 Medium risk", f"{distribution['Medium']:,}", RISK_COLORS["Medium"])
                        kpi(c3, "🔴 High risk", f"{distribution['High']:,}", RISK_COLORS["High"])

                        st.write("")

                        st.dataframe(results, use_container_width=True)

                        section("Prediction distribution")

                        fig, ax = plt.subplots(figsize=(8, 3.6))

                        bars = ax.bar(
                            CLASS_NAMES,
                            distribution.values,
                            color=[RISK_COLORS[n] for n in CLASS_NAMES],
                            width=0.55
                        )

                        for bar in bars:
                            ax.text(
                                bar.get_x() + bar.get_width() / 2,
                                bar.get_height(),
                                f"{int(bar.get_height()):,}",
                                ha="center",
                                va="bottom",
                                fontsize=11,
                                fontweight="bold",
                                color=INK
                            )

                        ax.grid(axis="x", visible=False)

                        st.pyplot(fig)
                        plt.close(fig)

                        st.download_button(
                            "📥 Download Predictions CSV",
                            data=results.to_csv(index=False).encode("utf-8"),
                            file_name="mental_health_predictions.csv",
                            mime="text/csv"
                        )

            except Exception as e:

                st.error(f"Prediction error: {e}")


# ==========================================
# 9. DISCLAIMER
# ==========================================

st.write("")

st.markdown(
    '<div class="disclaimer"><div style="font-size:1.4rem">⚠️</div>'
    '<div><b>Disclaimer.</b> This application is an educational machine learning '
    'prototype. Its predictions are not a clinical diagnosis and should not replace '
    'professional assessment.</div></div>',
    unsafe_allow_html=True
)