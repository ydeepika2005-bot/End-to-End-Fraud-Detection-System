import os
import json
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = os.path.join("data", "sample_transactions.csv")
MODEL_PATH = os.path.join("models", "fraud_model.pkl")
METRICS_PATH = os.path.join("models", "model_metrics.json")

# -------------------------------------------------------------------------
# CUSTOM PASTEL BEIGE & BLUSH-PINK CSS (ALL TEXT STRICTLY PURE BLACK #000000)
# -------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif !important;
    background-color: #F7F1E8 !important;
    color: #000000 !important;
}

/* Force pure black text everywhere */
h1, h2, h3, h4, h5, h6, p, span, label, div, li, a, td, th, caption, small, strong, em,
.stMarkdown, .stText, .stCaption, [data-testid="stMetricLabel"], [data-testid="stMetricValue"],
[data-testid="stSidebar"] *, [data-testid="stWidgetLabel"] *, [data-baseweb="select"] *,
[data-baseweb="input"] *, input, textarea, select {
    color: #000000 !important;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #F3DDE3 !important;
    border-right: 1px solid #E5D8D0 !important;
}

[data-testid="stSidebar"] .stRadio > div {
    gap: 6px;
}

[data-testid="stSidebar"] .stRadio label {
    background-color: #FFFDF9 !important;
    border: 1px solid #E5D8D0 !important;
    border-radius: 10px !important;
    padding: 8px 12px !important;
    margin-bottom: 4px !important;
    color: #000000 !important;
    font-weight: 500 !important;
}

[data-testid="stSidebar"] .stRadio label:hover {
    background-color: #EFE5D8 !important;
    border-color: #C98F9C !important;
}

/* Header & section titles */
.main-title {
    font-size: 30px !important;
    font-weight: 700 !important;
    color: #000000 !important;
    margin-bottom: 4px !important;
    letter-spacing: -0.02em;
}

.section-heading {
    font-size: 20px !important;
    font-weight: 600 !important;
    color: #000000 !important;
    margin-top: 16px !important;
    margin-bottom: 10px !important;
}

.subtitle-text {
    font-size: 14px !important;
    color: #000000 !important;
    margin-bottom: 18px !important;
}

/* KPI cards */
.kpi-card {
    background-color: #FFFDF9;
    border: 1px solid #E5D8D0;
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
    margin-bottom: 12px;
}

.kpi-label {
    font-size: 14px;
    font-weight: 500;
    color: #000000 !important;
    margin-bottom: 6px;
}

.kpi-value {
    font-size: 28px;
    font-weight: 700;
    color: #000000 !important;
    line-height: 1.2;
}

/* Soft info / secondary panels */
.panel-card {
    background-color: #EFE5D8;
    border: 1px solid #E5D8D0;
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 16px;
    color: #000000 !important;
}

.light-card {
    background-color: #FFFDF9;
    border: 1px solid #E5D8D0;
    border-radius: 14px;
    padding: 20px 22px;
    margin-bottom: 16px;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.03);
    color: #000000 !important;
}

/* Result alert boxes */
.result-fraud {
    background-color: #F3DDE3;
    border: 2px solid #C98F9C;
    border-radius: 14px;
    padding: 20px;
    margin-top: 14px;
    color: #000000 !important;
}

.result-legit {
    background-color: #EFE5D8;
    border: 2px solid #D8A7B1;
    border-radius: 14px;
    padding: 20px;
    margin-top: 14px;
    color: #000000 !important;
}

/* Inputs */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div,
.stNumberInput input,
.stTextInput input {
    background-color: #FFFCF8 !important;
    border: 1px solid #E5D8D0 !important;
    border-radius: 10px !important;
    color: #000000 !important;
}

input::placeholder {
    color: #000000 !important;
    opacity: 0.7 !important;
}

/* Buttons: dusty pink background, pure black text */
.stButton > button,
.stFormSubmitButton > button {
    background-color: #D8A7B1 !important;
    color: #000000 !important;
    border: 1px solid #C98F9C !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    padding: 10px 22px !important;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05) !important;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #C98F9C !important;
    color: #000000 !important;
    border-color: #C98F9C !important;
}

/* Tables & dataframes */
[data-testid="stDataFrame"] {
    background-color: #FFFDF9 !important;
    border: 1px solid #E5D8D0 !important;
    border-radius: 12px !important;
    padding: 6px !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def style_plotly_fig(fig, title: str):
    """Apply consistent pastel background and pure black text to every Plotly chart."""
    fig.update_layout(
        title=dict(text=title, font=dict(family="Inter", size=17, color="#000000")),
        paper_bgcolor="#FFFDF9",
        plot_bgcolor="#FFFDF9",
        font=dict(family="Inter", size=13, color="#000000"),
        legend=dict(font=dict(color="#000000"), bgcolor="#FFFDF9"),
        margin=dict(l=40, r=25, t=50, b=40),
        hoverlabel=dict(bgcolor="#EFE5D8", font_color="#000000", bordercolor="#E5D8D0"),
    )
    fig.update_xaxes(
        title_font=dict(color="#000000"),
        tickfont=dict(color="#000000"),
        gridcolor="#EFE5D8",
        linecolor="#E5D8D0",
    )
    fig.update_yaxes(
        title_font=dict(color="#000000"),
        tickfont=dict(color="#000000"),
        gridcolor="#EFE5D8",
        linecolor="#E5D8D0",
    )
    return fig


@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def render_kpi_card(label: str, value: str):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    df = load_data()
    model = load_model()
    metrics_data = load_metrics()

    # Sidebar Navigation
    st.sidebar.markdown(
        "<div style='font-size:20px; font-weight:700; color:#000000; margin-bottom:12px;'>"
        "Fraud Detection Dashboard</div>",
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Transaction Analysis",
            "Fraud Prediction",
            "Model Performance",
            "About Project",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.markdown(
        """
        <div style='background-color:#FFFDF9; border:1px solid #E5D8D0; border-radius:12px;
        padding:12px; margin-top:20px; font-size:13px; color:#000000;'>
        <strong>Note:</strong> Dataset is a clearly labeled synthetic dataset generated for educational
        and interview demonstration purposes.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Guardrail if train_model.py hasn't been executed yet
    if df is None or model is None or metrics_data is None:
        st.markdown("<div class='main-title'>End-to-End Fraud Detection System</div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class='result-fraud'>
                <strong>Setup Required:</strong> Model or dataset files were not found.<br>
                Run <code>python train_model.py</code> in your VS Code terminal first, then refresh this page.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    total_tx = len(df)
    fraud_tx = int(df["IsFraud"].sum())
    legit_tx = total_tx - fraud_tx
    fraud_pct = (fraud_tx / total_tx) * 100

    # =========================================================================
    # PAGE 1: OVERVIEW
    # =========================================================================
    if page == "Overview":
        st.markdown("<div class='main-title'>End-to-End Fraud Detection System</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='subtitle-text'>Financial transaction risk monitoring and machine learning classification dashboard.</div>",
            unsafe_allow_html=True,
        )

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            render_kpi_card("Total Transactions", f"{total_tx:,}")
        with col2:
            render_kpi_card("Fraudulent Transactions", f"{fraud_tx:,}")
        with col3:
            render_kpi_card("Legitimate Transactions", f"{legit_tx:,}")
        with col4:
            render_kpi_card("Fraud Percentage", f"{fraud_pct:.2f}%")

        c1, c2 = st.columns(2)
        with c1:
            pie_df = pd.DataFrame({
                "Status": ["Legitimate", "Fraudulent"],
                "Count": [legit_tx, fraud_tx],
            })
            fig_pie = px.pie(
                pie_df,
                names="Status",
                values="Count",
                hole=0.45,
                color="Status",
                color_discrete_map={"Legitimate": "#EFE5D8", "Fraudulent": "#C98F9C"},
            )
            fig_pie.update_traces(textfont_color="#000000", marker=dict(line=dict(color="#E5D8D0", width=1)))
            st.plotly_chart(style_plotly_fig(fig_pie, "Fraud vs Legitimate Transactions"), use_container_width=True)

        with c2:
            fig_bar = px.bar(
                pie_df,
                x="Status",
                y="Count",
                color="Status",
                text="Count",
                color_discrete_map={"Legitimate": "#EFE5D8", "Fraudulent": "#D8A7B1"},
            )
            fig_bar.update_traces(textfont_color="#000000", textposition="outside")
            st.plotly_chart(style_plotly_fig(fig_bar, "Fraud Distribution"), use_container_width=True)

        st.markdown("<div class='section-heading'>Active Production Model Summary</div>", unsafe_allow_html=True)
        best_name = metrics_data["best_model"]
        best_metrics = next(m for m in metrics_data["models"] if m["model_name"] == best_name)
        st.markdown(
            f"""
            <div class='panel-card'>
                <strong>Selected Best Model:</strong> {best_name} (selected by highest F1-score)<br>
                <strong>Accuracy:</strong> {best_metrics['accuracy']*100:.2f}% &nbsp;|&nbsp;
                <strong>Precision:</strong> {best_metrics['precision']*100:.2f}% &nbsp;|&nbsp;
                <strong>Recall:</strong> {best_metrics['recall']*100:.2f}% &nbsp;|&nbsp;
                <strong>F1-Score:</strong> {best_metrics['f1_score']*100:.2f}% &nbsp;|&nbsp;
                <strong>ROC-AUC:</strong> {best_metrics['roc_auc']:.4f}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # =========================================================================
    # PAGE 2: TRANSACTION ANALYSIS
    # =========================================================================
    elif page == "Transaction Analysis":
        st.markdown("<div class='main-title'>Transaction Analysis & EDA</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='subtitle-text'>Exploratory analysis of transaction amounts, risk categories, and data quality.</div>",
            unsafe_allow_html=True,
        )

        df_plot = df.copy()
        df_plot["Label"] = df_plot["IsFraud"].map({0: "Legitimate", 1: "Fraudulent"})

        c1, c2 = st.columns(2)
        with c1:
            fig_hist = px.histogram(
                df_plot,
                x="Amount",
                color="Label",
                nbins=40,
                barmode="overlay",
                color_discrete_map={"Legitimate": "#EFE5D8", "Fraudulent": "#C98F9C"},
            )
            fig_hist.update_traces(opacity=0.82)
            st.plotly_chart(style_plotly_fig(fig_hist, "Transaction Amount Distribution"), use_container_width=True)

        with c2:
            cat_fraud = df_plot.groupby("TransactionType")["IsFraud"].mean().reset_index()
            cat_fraud["FraudRatePct"] = (cat_fraud["IsFraud"] * 100).round(2)
            fig_cat = px.bar(
                cat_fraud,
                x="TransactionType",
                y="FraudRatePct",
                text="FraudRatePct",
                color_discrete_sequence=["#D8A7B1"],
            )
            fig_cat.update_traces(textfont_color="#000000", textposition="outside")
            fig_cat.update_layout(yaxis_title="Fraud Rate (%)")
            st.plotly_chart(style_plotly_fig(fig_cat, "Fraud Rate by Transaction Type (%)"), use_container_width=True)

        st.markdown("<div class='section-heading'>Missing Values & Data Preview</div>", unsafe_allow_html=True)
        missing_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values,
            "Data Type": [str(dt) for dt in df.dtypes.values],
        })
        st.dataframe(missing_df, use_container_width=True, hide_index=True)

        st.markdown("<div class='section-heading'>Sample Transactions</div>", unsafe_allow_html=True)
        st.dataframe(df.head(15), use_container_width=True, hide_index=True)

    # =========================================================================
    # PAGE 3: FRAUD PREDICTION
    # =========================================================================
    elif page == "Fraud Prediction":
        st.markdown("<div class='main-title'>Live Fraud Prediction</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='subtitle-text'>Enter transaction details below to estimate whether the transaction is legitimate or fraudulent.</div>",
            unsafe_allow_html=True,
        )

        with st.form("prediction_form"):
            c1, c2 = st.columns(2)
            with c1:
                amount = st.number_input("Transaction Amount ($)", min_value=1.0, max_value=100000.0, value=250.0, step=10.0)
                hour = st.slider("Hour of Day (0 - 23)", min_value=0, max_value=23, value=14)
                account_age = st.number_input("Account Age (Days)", min_value=1, max_value=5000, value=450, step=10)
                distance_km = st.number_input("Distance from Home (km)", min_value=0.0, max_value=5000.0, value=12.5, step=1.0)
            with c2:
                prev_tx_24h = st.number_input("Previous Transactions (Last 24h)", min_value=0, max_value=100, value=2, step=1)
                tx_type = st.selectbox("Transaction Type", ["Online", "POS", "ATM", "Wire Transfer", "UPI"])
                device_type = st.selectbox("Device Type", ["Mobile", "Desktop", "Card Terminal", "ATM Machine"])
                merchant_cat = st.selectbox(
                    "Merchant Category",
                    ["Grocery", "Electronics", "Travel", "Dining", "Crypto/Gaming", "Utilities"],
                )

            submitted = st.form_submit_button("Predict Transaction Risk")

        if submitted:
            input_df = pd.DataFrame([{
                "Amount": amount,
                "Hour": hour,
                "AccountAgeDays": account_age,
                "DistanceFromHomeKm": distance_km,
                "PrevTransactions24h": prev_tx_24h,
                "TransactionType": tx_type,
                "DeviceType": device_type,
                "MerchantCategory": merchant_cat,
            }])

            prediction = int(model.predict(input_df)[0])
            fraud_prob = float(model.predict_proba(input_df)[0][1])

            if prediction == 1:
                st.markdown(
                    f"""
                    <div class='result-fraud'>
                        <h3 style='margin:0 0 8px 0; color:#000000;'>Fraudulent transaction detected</h3>
                        <p style='margin:0; font-size:15px; color:#000000;'>
                            <strong>Estimated Fraud Probability:</strong> {fraud_prob * 100:.2f}%<br>
                            <strong>Recommendation:</strong> Flag this transaction for manual verification.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class='result-legit'>
                        <h3 style='margin:0 0 8px 0; color:#000000;'>Transaction appears legitimate.</h3>
                        <p style='margin:0; font-size:15px; color:#000000;'>
                            <strong>Estimated Fraud Probability:</strong> {fraud_prob * 100:.2f}%<br>
                            <strong>Recommendation:</strong> Risk appears low under standard rules.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                "<div class='panel-card' style='margin-top:12px; font-size:13px;'>"
                "<strong>Disclaimer:</strong> This prediction is a machine learning estimate generated from historical/synthetic patterns, "
                "not a guaranteed financial or legal decision.</div>",
                unsafe_allow_html=True,
            )

    # =========================================================================
    # PAGE 4: MODEL PERFORMANCE
    # =========================================================================
    elif page == "Model Performance":
        st.markdown("<div class='main-title'>Model Performance & Evaluation</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='subtitle-text'>Real evaluation metrics calculated on the stratified test set.</div>",
            unsafe_allow_html=True,
        )

        models_list = metrics_data["models"]
        best_name = metrics_data["best_model"]
        selected_name = st.selectbox(
            "Select Model to Inspect",
            [m["model_name"] for m in models_list],
            index=[m["model_name"] for m in models_list].index(best_name),
        )
        selected_metrics = next(m for m in models_list if m["model_name"] == selected_name)

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            render_kpi_card("Accuracy", f"{selected_metrics['accuracy']*100:.2f}%")
        with c2:
            render_kpi_card("Precision", f"{selected_metrics['precision']*100:.2f}%")
        with c3:
            render_kpi_card("Recall", f"{selected_metrics['recall']*100:.2f}%")
        with c4:
            render_kpi_card("F1-Score", f"{selected_metrics['f1_score']*100:.2f}%")
        with c5:
            render_kpi_card("ROC-AUC", f"{selected_metrics['roc_auc']:.4f}")

        st.markdown(
            """
            <div class='panel-card'>
                <strong>Why Accuracy Alone Is Not Enough:</strong> In fraud detection, most transactions are legitimate.
                A model that predicts "Legitimate" for every transaction can still score high accuracy while missing every fraud case.
                That is why we prioritize <strong>Recall</strong> (catching real fraud), <strong>Precision</strong> (minimizing false alarms),
                <strong>F1-Score</strong> (balance of both), and <strong>ROC-AUC</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_left, col_right = st.columns(2)
        with col_left:
            cm = selected_metrics["confusion_matrix"]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Predicted Legitimate", "Predicted Fraud"],
                    y=["Actual Legitimate", "Actual Fraud"],
                    text=cm,
                    texttemplate="%{text}",
                    textfont=dict(size=16, color="#000000"),
                    colorscale=[[0, "#FFFDF9"], [0.5, "#EFE5D8"], [1, "#D8A7B1"]],
                    showscale=False,
                )
            )
            st.plotly_chart(style_plotly_fig(fig_cm, f"Confusion Matrix — {selected_name}"), use_container_width=True)

        with col_right:
            comp_rows = []
            for m in models_list:
                for metric_key, label in [
                    ("accuracy", "Accuracy"),
                    ("precision", "Precision"),
                    ("recall", "Recall"),
                    ("f1_score", "F1-Score"),
                    ("roc_auc", "ROC-AUC"),
                ]:
                    comp_rows.append({"Model": m["model_name"], "Metric": label, "Score": m[metric_key]})
            comp_df = pd.DataFrame(comp_rows)
            fig_comp = px.bar(
                comp_df,
                x="Metric",
                y="Score",
                color="Model",
                barmode="group",
                color_discrete_sequence=["#D8A7B1", "#C98F9C", "#EFE5D8"],
            )
            fig_comp.update_layout(yaxis_range=[0, 1.05])
            st.plotly_chart(style_plotly_fig(fig_comp, "Model Performance Comparison"), use_container_width=True)

    # =========================================================================
    # PAGE 5: ABOUT PROJECT
    # =========================================================================
    elif page == "About Project":
        st.markdown("<div class='main-title'>About This Project</div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class='light-card'>
                <h3 style='margin-top:0;'>Project Objective</h3>
                <p>This End-to-End Fraud Detection System analyzes financial transaction attributes and predicts
                whether a transaction is <strong>Legitimate</strong> or <strong>Fraudulent</strong> using supervised machine learning.</p>
                <h3>Technology Stack</h3>
                <ul>
                    <li><strong>Python</strong> — Core programming language</li>
                    <li><strong>Pandas &amp; NumPy</strong> — Data processing and numerical computation</li>
                    <li><strong>Scikit-learn</strong> — Preprocessing pipeline, stratified split, Random Forest, evaluation</li>
                    <li><strong>XGBoost &amp; LightGBM</strong> — Optional gradient boosting models for comparison</li>
                    <li><strong>Joblib</strong> — Model serialization and loading</li>
                    <li><strong>Streamlit &amp; Plotly</strong> — Interactive pastel fintech dashboard and visualizations</li>
                </ul>
                <h3>Pipeline Highlights</h3>
                <ul>
                    <li>Stratified train-test split preserves class imbalance ratio.</li>
                    <li>Preprocessing (<code>StandardScaler</code> + <code>OneHotEncoder</code>) is fit strictly on training data inside a <code>Pipeline</code> to prevent data leakage.</li>
                    <li>Class imbalance is handled using <code>class_weight="balanced"</code> (and <code>scale_pos_weight</code> for XGBoost).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()