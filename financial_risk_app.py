"""
Financial Risk Assessment — Streamlit App
Model: LightGBM v3  |  Design: Dark industrial / data-terminal aesthetic
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FinRisk · AI Credit Scorer",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=Syne:wght@400;600;700;800&display=swap');

/* ─── Reset & base ─────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #080C10;
    color: #C8D6E0;
}
.stApp { background: #080C10; }

/* ─── Hide Streamlit chrome ────────────────────── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem 4rem 3rem; max-width: 1400px; }

/* ─── Scanline overlay ─────────────────────────── */
.stApp::before {
    content: "";
    position: fixed; inset: 0;
    background: repeating-linear-gradient(
        0deg,
        transparent,
        transparent 2px,
        rgba(0,255,180,0.018) 2px,
        rgba(0,255,180,0.018) 4px
    );
    pointer-events: none; z-index: 9999;
}

/* ─── Hero header ──────────────────────────────── */
.hero-wrap {
    border-bottom: 1px solid rgba(0,255,180,0.18);
    padding-bottom: 1.6rem;
    margin-bottom: 2.4rem;
}
.hero-badge {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.22em;
    color: #00FFB4;
    text-transform: uppercase;
    background: rgba(0,255,180,0.08);
    border: 1px solid rgba(0,255,180,0.25);
    padding: 0.25rem 0.7rem;
    border-radius: 2px;
    display: inline-block;
    margin-bottom: 0.8rem;
}
.hero-title {
    font-size: 3rem;
    font-weight: 800;
    line-height: 1.05;
    color: #F0F8FF;
    margin: 0;
    letter-spacing: -0.02em;
}
.hero-title span { color: #00FFB4; }
.hero-sub {
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    color: #6B8099;
    margin-top: 0.5rem;
    letter-spacing: 0.05em;
}

/* ─── Section labels ───────────────────────────── */
.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #00FFB4;
    margin-bottom: 0.8rem;
    border-left: 2px solid #00FFB4;
    padding-left: 0.6rem;
}

/* ─── Card panels ──────────────────────────────── */
.panel {
    background: #0D1318;
    border: 1px solid #1A2530;
    border-radius: 6px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.2rem;
}
.panel-accent {
    border-color: rgba(0,255,180,0.22);
}

/* ─── Risk result block ────────────────────────── */
.risk-result {
    text-align: center;
    padding: 2.4rem 1rem;
    border-radius: 8px;
    margin-bottom: 1rem;
}
.risk-label-text {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.3em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.risk-value {
    font-size: 3.6rem;
    font-weight: 800;
    line-height: 1;
    letter-spacing: -0.03em;
}
.risk-conf {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    margin-top: 0.5rem;
    opacity: 0.7;
}
/* risk color variants */
.risk-low    { background: #061410; border: 1px solid #00C87A; color: #00C87A; }
.risk-medium { background: #131006; border: 1px solid #F0A000; color: #F0A000; }
.risk-high   { background: #130808; border: 1px solid #FF3E3E; color: #FF3E3E; }

/* ─── Metric tiles ─────────────────────────────── */
.metric-row { display: flex; gap: 0.8rem; margin-bottom: 1rem; }
.metric-tile {
    flex: 1;
    background: #0D1318;
    border: 1px solid #1A2530;
    border-radius: 5px;
    padding: 1rem 1.1rem;
}
.metric-tile-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #4A6070;
    margin-bottom: 0.3rem;
}
.metric-tile-value {
    font-size: 1.5rem;
    font-weight: 700;
    color: #F0F8FF;
}
.metric-tile-sub {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #4A6070;
}

/* ─── Streamlit inputs ─────────────────────────── */
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label,
div[data-testid="stNumberInput"] label {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.68rem !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    color: #6B8099 !important;
}
div[data-testid="stSelectbox"] > div > div,
div[data-testid="stNumberInput"] input {
    background: #0D1318 !important;
    border-color: #1A2530 !important;
    color: #C8D6E0 !important;
    border-radius: 4px !important;
}
div[data-testid="stSlider"] .stSlider > div > div > div > div {
    background-color: #00FFB4 !important;
}

/* ─── Button ───────────────────────────────────── */
.stButton > button {
    width: 100%;
    background: #00FFB4 !important;
    color: #080C10 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.8rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    border: none !important;
    border-radius: 4px !important;
    padding: 0.75rem 1.5rem !important;
    cursor: pointer !important;
    transition: opacity 0.15s !important;
}
.stButton > button:hover { opacity: 0.88 !important; }

/* ─── Divider ──────────────────────────────────── */
hr { border-color: #1A2530 !important; margin: 1.5rem 0 !important; }

/* ─── Tab styling ──────────────────────────────── */
button[data-baseweb="tab"] {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    color: #6B8099 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #00FFB4 !important;
    border-bottom-color: #00FFB4 !important;
}

/* ─── Plotly chart container ───────────────────── */
.js-plotly-plot { border-radius: 6px; }

/* ─── Sidebar ──────────────────────────────────── */
[data-testid="stSidebar"] { background: #080C10 !important; }

/* ─── Info / warning boxes ─────────────────────── */
.stAlert { border-radius: 4px !important; }

/* ─── No model warning ─────────────────────────── */
.no-model-box {
    background: #131006;
    border: 1px dashed rgba(240,160,0,0.4);
    border-radius: 6px;
    padding: 1.2rem 1.4rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #F0A000;
    line-height: 1.8;
}
</style>
""", unsafe_allow_html=True)


# ── Feature engineering (mirrors the notebook exactly) ──────────────────────────
def engineer_features(raw: dict) -> pd.DataFrame:
    df = pd.DataFrame([raw])
    payment_order = {'Poor': 0, 'Fair': 1, 'Good': 2, 'Excellent': 3}
    df['Payment_History_Score'] = df['Payment History'].map(payment_order)
    df['Loan_to_Income']        = df['Loan Amount'] / (df['Income'] + 1)
    df['Loan_to_Assets']        = df['Loan Amount'] / (df['Assets Value'] + 1)
    df['Debt_Burden']           = df['Debt-to-Income Ratio'] * df['Loan Amount']
    df['Net_Worth_Proxy']       = df['Assets Value'] - df['Loan Amount']
    df['Income_per_Dependent']  = df['Income'] / (df['Number of Dependents'] + 1)
    df['CreditScore_Norm']      = (df['Credit Score'] - 600) / 200
    df['Credit_Health']         = (df['CreditScore_Norm'] * 0.6 +
                                   df['Payment_History_Score'] / 3 * 0.4)
    df['Stability_Score']       = (df['Years at Current Job'] / 19 * 0.5 +
                                   (df['Age'] - 18) / 51 * 0.5)
    df['Risk_Composite']        = (df['Debt-to-Income Ratio'] * 0.40 +
                                   (1 - df['CreditScore_Norm']) * 0.35 +
                                   df['Previous Defaults'] / 4 * 0.25)
    df['DTI_x_LoanIncome']      = df['Debt-to-Income Ratio'] * df['Loan_to_Income']
    df['Credit_x_Defaults']     = df['Credit_Health'] * (1 - df['Previous Defaults'] / 4)
    df['Income_x_Assets']       = np.log1p(df['Income']) * np.log1p(df['Assets Value'])
    for col in ['Income', 'Assets Value', 'Loan Amount', 'Debt_Burden', 'Income_per_Dependent']:
        df[f'Log_{col.replace(" ", "_")}'] = np.log1p(df[col].clip(lower=0))
    df['Log_Net_Worth']    = np.log1p(df['Net_Worth_Proxy'].clip(lower=0))
    df['Age_Group']        = pd.cut(df['Age'], bins=[17,25,35,45,55,70],
                                    labels=[0,1,2,3,4]).astype(int)
    df['Has_Defaults']     = (df['Previous Defaults'] > 0).astype(int)
    df['Multiple_Defaults']= (df['Previous Defaults'] > 2).astype(int)
    str_cols = [c for c in df.columns if pd.api.types.is_string_dtype(df[c])]
    df = pd.get_dummies(df, columns=str_cols, dtype=int)
    return df


# ── Model loader ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(path: str):
    try:
        bundle = joblib.load(path)
        return bundle, None
    except Exception as e:
        return None, str(e)


# ── Gauge chart ────────────────────────────────────────────────────────────────
def make_gauge(value: float, color: str, title: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(value * 100, 1),
        number={"suffix": "%", "font": {"size": 26, "color": "#F0F8FF",
                                         "family": "Space Mono"}},
        title={"text": title,
               "font": {"size": 11, "color": "#6B8099", "family": "Space Mono"}},
        gauge={
            "axis": {"range": [0, 100], "tickfont": {"color": "#4A6070", "size": 9},
                     "tickcolor": "#1A2530", "dtick": 25},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "#0D1318",
            "bordercolor": "#1A2530",
            "borderwidth": 1,
            "steps": [
                {"range": [0, 33],  "color": "#0D1318"},
                {"range": [33, 66], "color": "#0D1318"},
                {"range": [66, 100],"color": "#0D1318"},
            ],
            "threshold": {"line": {"color": color, "width": 3},
                          "thickness": 0.8, "value": value * 100},
        },
    ))
    fig.update_layout(
        height=180, margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="#080C10", plot_bgcolor="#080C10", font_color="#C8D6E0",
    )
    return fig


# ── Bar chart for probabilities ─────────────────────────────────────────────────
def make_proba_bar(probs: list) -> go.Figure:
    labels = ["LOW", "MEDIUM", "HIGH"]
    colors = ["#00C87A", "#F0A000", "#FF3E3E"]
    fig = go.Figure(go.Bar(
        x=labels, y=[p * 100 for p in probs],
        marker_color=colors,
        marker_line_color="#080C10", marker_line_width=2,
        text=[f"{p*100:.1f}%" for p in probs],
        textposition="outside",
        textfont={"family": "Space Mono", "size": 11, "color": "#C8D6E0"},
    ))
    fig.update_layout(
        height=230,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="#080C10", plot_bgcolor="#080C10",
        font={"family": "Syne", "color": "#C8D6E0"},
        xaxis={"showgrid": False, "tickfont": {"family": "Space Mono", "size": 10,
                                                "color": "#6B8099"}},
        yaxis={"range": [0, 115], "showgrid": True,
               "gridcolor": "#1A2530", "tickfont": {"size": 9},
               "ticksuffix": "%"},
        showlegend=False,
    )
    return fig


# ── Risk factor radar ───────────────────────────────────────────────────────────
def make_radar(raw: dict) -> go.Figure:
    dti   = min(raw['Debt-to-Income Ratio'] / 0.6, 1.0)
    defs  = min(raw['Previous Defaults'] / 4, 1.0)
    ltv   = min(raw['Loan Amount'] / max(raw['Assets Value'], 1), 1.0)
    cs    = 1 - min((raw['Credit Score'] - 500) / 350, 1.0)   # inverted: low score = high risk
    stab  = 1 - min(raw['Years at Current Job'] / 19, 1.0)    # inverted
    cats  = ['DTI', 'Defaults', 'Loan/Assets', 'Credit Risk', 'Instability']
    vals  = [dti, defs, ltv, cs, stab]
    vals += [vals[0]]
    cats += [cats[0]]
    fig = go.Figure(go.Scatterpolar(
        r=vals, theta=cats, fill='toself',
        fillcolor='rgba(255,62,62,0.12)',
        line={"color": "#FF3E3E", "width": 1.5},
        marker={"color": "#FF3E3E", "size": 5},
    ))
    fig.update_layout(
        height=270,
        margin=dict(l=40, r=40, t=30, b=20),
        paper_bgcolor="#080C10", plot_bgcolor="#080C10",
        polar={
            "bgcolor": "#0D1318",
            "radialaxis": {"visible": True, "range": [0, 1],
                           "tickfont": {"size": 8, "color": "#4A6070"},
                           "gridcolor": "#1A2530", "linecolor": "#1A2530"},
            "angularaxis": {"tickfont": {"family": "Space Mono", "size": 9,
                                         "color": "#6B8099"},
                            "gridcolor": "#1A2530", "linecolor": "#1A2530"},
        },
        showlegend=False,
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  HERO HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero-wrap">
  <div class="hero-badge">⬡ · Financial Intelligence</div>
  <h1 class="hero-title">Fin<span>Risk</span> Assessor</h1>
  <p class="hero-sub">// AI-POWERED CREDIT RISK CLASSIFICATION </p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL PATH SELECTOR
# ══════════════════════════════════════════════════════════════════════════════
with st.expander("⚙  Model configuration", expanded=False):
    model_path = st.text_input(
        "Path to lgbm_risk_model.joblib",
        value="lgbm_risk_model.joblib",
        help="Absolute path to the saved model bundle produced by the notebook.",
    )

bundle, load_err = load_model(model_path)
model_loaded = bundle is not None


# ══════════════════════════════════════════════════════════════════════════════
#  LAYOUT: two-column split
# ══════════════════════════════════════════════════════════════════════════════
left_col, right_col = st.columns([1.05, 1], gap="large")

# ── LEFT: input form ──────────────────────────────────────────────────────────
with left_col:
    st.markdown('<div class="section-label">01 — Applicant Profile</div>', unsafe_allow_html=True)
    with st.container():
        c1, c2 = st.columns(2)
        with c1:
            age    = st.number_input("Age", 18, 70, 45, 1)
            income = st.number_input("Annual Income ($)", 5000, 500000, 55000, 1000)
            credit = st.slider("Credit Score", 300, 850, 680)
        with c2:
            gender  = st.selectbox("Gender", ["Male", "Female", "Non-binary"])
            marital = st.selectbox("Marital Status Change", [0, 1, 2, 3],
                                   format_func=lambda x: f"{x} change(s)")
            dependents = st.number_input("Number of Dependents", 0, 10, 1)

    st.markdown('<div class="section-label" style="margin-top:1.4rem">02 — Loan Details</div>',
                unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    with c3:
        loan_amount  = st.number_input("Loan Amount ($)", 1000, 500000, 35000, 500)
        loan_purpose = st.selectbox("Loan Purpose", ["Personal", "Auto", "Home", "Business", "Education"])
        dti          = st.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.35, 0.01)
    with c4:
        assets       = st.number_input("Assets Value ($)", 1000, 2_000_000, 150000, 1000)
        pay_history  = st.selectbox("Payment History", ["Poor", "Fair", "Good", "Excellent"])
        job_years    = st.slider("Years at Current Job", 0, 19, 5)

    st.markdown('<div class="section-label" style="margin-top:1.4rem">03 — Risk History</div>',
                unsafe_allow_html=True)
    prev_defaults = st.slider("Previous Defaults", 0, 4, 1)

    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("⬡  RUN RISK ASSESSMENT")


# ── RIGHT: results pane ───────────────────────────────────────────────────────
with right_col:
    st.markdown('<div class="section-label">04 — Assessment Output</div>', unsafe_allow_html=True)

    if not model_loaded:
        st.markdown(f"""
        <div class="no-model-box">
        ⚠ MODEL NOT LOADED<br><br>
        {'Error: ' + load_err if load_err else 'Provide the path to lgbm_risk_model.joblib above.'}<br><br>
        Expected bundle keys:<br>
        &nbsp;&nbsp;model · scaler · feature_names · cont_cols · label_map
        </div>
        """, unsafe_allow_html=True)

    elif not run_btn:
        st.markdown("""
        <div class="panel" style="text-align:center; padding: 3rem 1rem; color:#2A3A4A;">
            <div style="font-size:2.5rem; margin-bottom:0.6rem;">⬡</div>
            <div style="font-family:'Space Mono',monospace; font-size:0.7rem; letter-spacing:0.2em; text-transform:uppercase;">
                Configure inputs and press<br>RUN RISK ASSESSMENT
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        # ── Build raw input dict
        raw = {
            'Age': age,
            'Gender': gender,
            'Income': income,
            'Credit Score': credit,
            'Loan Amount': loan_amount,
            'Loan Purpose': loan_purpose,
            'Years at Current Job': job_years,
            'Payment History': pay_history,
            'Debt-to-Income Ratio': dti,
            'Assets Value': assets,
            'Number of Dependents': dependents,
            'Previous Defaults': prev_defaults,
            'Marital Status Change': marital,
        }

        # ── Engineer features & align schema
        try:
            feat_names = bundle['feature_names']
            cont_cols  = bundle['cont_cols']
            label_map  = bundle['label_map']   # {0:'Low', 1:'Medium', 2:'High'}
            scaler_obj = bundle['scaler']
            mdl        = bundle['model']

            df_feat = engineer_features(raw)
            for col in feat_names:
                if col not in df_feat.columns:
                    df_feat[col] = 0
            df_feat = df_feat[feat_names]
            df_feat[cont_cols] = scaler_obj.transform(df_feat[cont_cols])

            probas = mdl.predict_proba(df_feat)[0]   # [p_low, p_med, p_high]
            pred   = int(mdl.predict(df_feat)[0])
            label  = label_map[pred]
            conf   = probas.max()

            risk_class = {0: "risk-low", 1: "risk-medium", 2: "risk-high"}[pred]
            risk_emoji = {0: "✓", 1: "⚠", 2: "✗"}[pred]

            # ── RESULT BLOCK
            st.markdown(f"""
            <div class="risk-result {risk_class}">
                <div class="risk-label-text">RISK CLASSIFICATION</div>
                <div class="risk-value">{risk_emoji} {label.upper()}</div>
                <div class="risk-conf">Confidence: {conf*100:.1f}% </div>
            </div>
            """, unsafe_allow_html=True)

            # ── PROB BARS
            st.plotly_chart(make_proba_bar(probas.tolist()), use_container_width=True,
                            config={"displayModeBar": False})

            # ── TABS: derived metrics + radar
            tab1, tab2 = st.tabs(["DERIVED METRICS", "RISK RADAR"])

            with tab1:
                net_worth = assets - loan_amount
                lti       = loan_amount / max(income, 1)
                credit_h  = ((credit - 600) / 200 * 0.6 +
                             {'Poor':0,'Fair':1,'Good':2,'Excellent':3}[pay_history] / 3 * 0.4)
                risk_comp = (dti * 0.40 +
                             (1 - (credit - 600) / 200) * 0.35 +
                             prev_defaults / 4 * 0.25)

                st.markdown(f"""
                <div class="metric-row">
                    <div class="metric-tile">
                        <div class="metric-tile-label">Net Worth</div>
                        <div class="metric-tile-value">${net_worth:,.0f}</div>
                        <div class="metric-tile-sub">Assets − Loan</div>
                    </div>
                    <div class="metric-tile">
                        <div class="metric-tile-label">Loan / Income</div>
                        <div class="metric-tile-value">{lti:.2f}x</div>
                        <div class="metric-tile-sub">Leverage ratio</div>
                    </div>
                </div>
                <div class="metric-row">
                    <div class="metric-tile">
                        <div class="metric-tile-label">Credit Health</div>
                        <div class="metric-tile-value">{credit_h:.3f}</div>
                        <div class="metric-tile-sub">Score + payment composite</div>
                    </div>
                    <div class="metric-tile">
                        <div class="metric-tile-label">Risk Composite</div>
                        <div class="metric-tile-value">{risk_comp:.3f}</div>
                        <div class="metric-tile-sub">DTI · credit · defaults</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Mini gauges
                g1, g2, g3 = st.columns(3)
                with g1:
                    st.plotly_chart(make_gauge(probas[0], "#00C87A", "P(LOW)"),
                                    use_container_width=True, config={"displayModeBar": False})
                with g2:
                    st.plotly_chart(make_gauge(probas[1], "#F0A000", "P(MED)"),
                                    use_container_width=True, config={"displayModeBar": False})
                with g3:
                    st.plotly_chart(make_gauge(probas[2], "#FF3E3E", "P(HIGH)"),
                                    use_container_width=True, config={"displayModeBar": False})

            with tab2:
                st.plotly_chart(make_radar(raw), use_container_width=True,
                                config={"displayModeBar": False})
                st.markdown("""
                <div style="font-family:'Space Mono',monospace; font-size:0.62rem;
                            color:#4A6070; text-align:center; margin-top:-0.5rem;">
                    Higher values = higher risk contribution per axis
                </div>
                """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Prediction error: {e}")


st.markdown("""
<div style="font-family:'Space Mono',monospace; font-size:0.6rem; color:#2A3A4A;
            text-align:center; margin-top:2rem; letter-spacing:0.12em;">
    FINRISK ASSESSOR · NOT FINANCIAL ADVICE
</div>
""", unsafe_allow_html=True)