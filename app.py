import json
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from preprocess import clean_text

st.set_page_config(page_title="Clinical Trial Disease Classifier", page_icon="🧬", layout="wide")

MODELS_DIR = "models"
DATA_DIR = "data"

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: radial-gradient(circle at 15% 10%, #10192b 0%, #070b13 45%, #05070c 100%);
    color: #E7ECF5;
}

section[data-testid="stSidebar"] {
    background: #0b1220;
    border-right: 1px solid rgba(255,255,255,0.06);
}

.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }

.hero {
    padding: 28px 32px;
    border-radius: 20px;
    background: linear-gradient(135deg, rgba(56,189,248,0.14), rgba(129,140,248,0.10));
    border: 1px solid rgba(148,163,255,0.18);
    margin-bottom: 24px;
}
.hero h1 {
    font-size: 30px; font-weight: 800; margin: 0 0 6px 0;
    background: linear-gradient(90deg, #7dd3fc, #a5b4fc, #f0abfc);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { color: #9AA7C7; margin: 0; font-size: 15px; }

.metric-card {
    background: #0e1626;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 18px 20px;
}
.metric-card .label { color: #8592B0; font-size: 12.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; }
.metric-card .value { font-size: 26px; font-weight: 800; color: #F1F5FF; margin-top: 4px; }

.pill {
    display: inline-block; padding: 5px 14px; border-radius: 999px;
    font-size: 12.5px; font-weight: 600; letter-spacing: 0.02em;
    background: rgba(56,189,248,0.14); color: #7dd3fc; border: 1px solid rgba(125,211,252,0.3);
}

.pred-card {
    background: linear-gradient(135deg, rgba(34,211,238,0.12), rgba(168,85,247,0.10));
    border: 1px solid rgba(168,197,255,0.25);
    border-radius: 18px;
    padding: 26px 28px;
    text-align: center;
    margin-top: 10px;
}
.pred-card .cat { font-size: 28px; font-weight: 800; color: #fff; margin-top: 6px; }
.pred-card .conf { color: #9AA7C7; font-size: 14px; margin-top: 4px; }

textarea, .stTextArea textarea {
    background: #0d1526 !important; color: #E7ECF5 !important;
    border: 1px solid rgba(255,255,255,0.09) !important; border-radius: 12px !important;
}

.stButton>button {
    background: linear-gradient(90deg, #22d3ee, #818cf8);
    color: #05070c; font-weight: 700; border: none; border-radius: 10px;
    padding: 0.6rem 1.4rem; transition: 0.15s ease;
}
.stButton>button:hover { transform: translateY(-1px); box-shadow: 0 8px 20px rgba(129,140,248,0.35); }

div[data-testid="stTabs"] button { color: #8592B0; font-weight: 600; }
div[data-testid="stTabs"] button[aria-selected="true"] { color: #7dd3fc; }

hr { border-color: rgba(255,255,255,0.08); }
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-thumb { background: #263049; border-radius: 8px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_TEMPLATE = "plotly_dark"
COLORWAY = ["#22d3ee", "#818cf8", "#f472b6", "#facc15", "#4ade80", "#fb923c", "#a78bfa", "#38bdf8"]


@st.cache_resource
def load_artifacts():
    model = joblib.load(f"{MODELS_DIR}/best_model.joblib")
    vectorizer = joblib.load(f"{MODELS_DIR}/vectorizer.joblib")
    label_encoder = joblib.load(f"{MODELS_DIR}/label_encoder.joblib")
    with open(f"{MODELS_DIR}/results.json") as f:
        results = json.load(f)
    with open(f"{DATA_DIR}/eda_summary.json") as f:
        eda = json.load(f)
    return model, vectorizer, label_encoder, results, eda


@st.cache_data
def load_processed_data():
    return pd.read_csv(f"{DATA_DIR}/processed_clinical_trials.csv")


model, vectorizer, label_encoder, results, eda = load_artifacts()
df = load_processed_data()

st.markdown(
    """
    <div class="hero">
        <span class="pill">Medical NLP · Machine Learning</span>
        <h1>🧬 Clinical Trial Disease Category Classifier</h1>
        <p>Predict the disease category of a clinical trial from its brief summary text, and explore patterns across 60,000+ real clinical trial records.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 📊 Dataset Snapshot")
    st.markdown(f"**Total trials:** {results['n_samples']:,}")
    st.markdown(f"**Disease categories:** {len(results['labels'])}")
    st.markdown(f"**Best model:** {results['best_model_name']}")
    st.markdown("---")
    st.markdown("### 🏷️ Categories")
    for cat in results["labels"]:
        st.markdown(f"- {cat}")
    st.markdown("---")
    st.caption("GUVI × HCL Capstone Project")
    st.caption("Clinical Trial Disease Category Classification")

tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📈 Exploratory Analysis", "🧪 Model Performance"])

with tab1:
    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown("#### Enter a clinical trial brief summary")
        default_text = (
            "This study evaluates the efficacy of a novel insulin regimen in patients with "
            "poorly controlled blood glucose levels, assessing HbA1c reduction over 24 weeks."
        )
        user_input = st.text_area("Brief Summary", value=default_text, height=180, label_visibility="collapsed")
        predict_clicked = st.button("Predict Disease Category", use_container_width=True)

    with col2:
        if predict_clicked and user_input.strip():
            cleaned = clean_text(user_input)
            vec = vectorizer.transform([cleaned])

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(vec)[0]
            else:
                scores = model.decision_function(vec)[0]
                exp_scores = pd.Series(scores).apply(lambda x: 2.718281828 ** x)
                probs = (exp_scores / exp_scores.sum()).values

            pred_idx = probs.argmax()
            pred_label = label_encoder.inverse_transform([pred_idx])[0]
            confidence = probs[pred_idx] * 100

            st.markdown(
                f"""
                <div class="pred-card">
                    <div class="label" style="color:#9AA7C7;font-size:13px;">PREDICTED CATEGORY</div>
                    <div class="cat">{pred_label}</div>
                    <div class="conf">Confidence: {confidence:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            prob_df = pd.DataFrame({
                "Category": label_encoder.classes_,
                "Probability": probs * 100,
            }).sort_values("Probability", ascending=True)

            fig = px.bar(
                prob_df, x="Probability", y="Category", orientation="h",
                template=PLOTLY_TEMPLATE, color="Probability",
                color_continuous_scale=["#1e293b", "#22d3ee"],
            )
            fig.update_layout(
                height=360, margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                coloraxis_showscale=False, xaxis_title="Confidence (%)", yaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Enter a clinical trial summary and click **Predict Disease Category** to see results here.")

with tab2:
    st.markdown("#### Disease Category Distribution")
    counts_df = pd.DataFrame(
        list(eda["category_counts"].items()), columns=["Category", "Count"]
    ).sort_values("Count", ascending=False)

    c1, c2 = st.columns([3, 2])
    with c1:
        fig1 = px.bar(
            counts_df, x="Category", y="Count", template=PLOTLY_TEMPLATE,
            color="Category", color_discrete_sequence=COLORWAY,
        )
        fig1.update_layout(
            height=380, showlegend=False, margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig1, use_container_width=True)
    with c2:
        fig2 = px.pie(
            counts_df, names="Category", values="Count", template=PLOTLY_TEMPLATE,
            hole=0.55, color_discrete_sequence=COLORWAY,
        )
        fig2.update_layout(
            height=380, margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=-0.25),
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Average Summary Length by Category (words)")
    len_df = pd.DataFrame(
        list(eda["avg_summary_length"].items()), columns=["Category", "Avg Words"]
    ).sort_values("Avg Words", ascending=False)
    fig3 = px.bar(
        len_df, x="Avg Words", y="Category", orientation="h", template=PLOTLY_TEMPLATE,
        color="Avg Words", color_continuous_scale=["#1e293b", "#a78bfa"],
    )
    fig3.update_layout(
        height=360, margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False,
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown("#### Top Keywords per Disease Category")
    selected_cat = st.selectbox("Choose a category", options=list(eda["top_keywords"].keys()))
    kw_df = pd.DataFrame(eda["top_keywords"][selected_cat], columns=["Keyword", "Frequency"])
    fig4 = px.bar(
        kw_df.sort_values("Frequency"), x="Frequency", y="Keyword", orientation="h",
        template=PLOTLY_TEMPLATE, color="Frequency", color_continuous_scale=["#1e293b", "#22d3ee"],
    )
    fig4.update_layout(
        height=420, margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False,
    )
    st.plotly_chart(fig4, use_container_width=True)

    st.markdown("#### Trial Phase & Status Distribution")
    c3, c4 = st.columns(2)
    with c3:
        phase_df = pd.DataFrame(list(eda["phase_distribution"].items()), columns=["Phase", "Count"])
        fig5 = px.bar(phase_df, x="Phase", y="Count", template=PLOTLY_TEMPLATE, color_discrete_sequence=COLORWAY)
        fig5.update_layout(height=340, showlegend=False, margin=dict(l=10, r=10, t=20, b=10),
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig5, use_container_width=True)
    with c4:
        status_df = pd.DataFrame(list(eda["status_distribution"].items()), columns=["Status", "Count"])
        fig6 = px.bar(status_df, x="Status", y="Count", template=PLOTLY_TEMPLATE, color_discrete_sequence=COLORWAY)
        fig6.update_layout(height=340, showlegend=False, margin=dict(l=10, r=10, t=20, b=10),
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig6, use_container_width=True)

with tab3:
    st.markdown("#### Model Comparison")
    comp_df = pd.DataFrame(results["all_results"]).T.reset_index().rename(columns={"index": "Model"})
    comp_melt = comp_df.melt(id_vars="Model", var_name="Metric", value_name="Score")

    fig7 = px.bar(
        comp_melt, x="Model", y="Score", color="Metric", barmode="group",
        template=PLOTLY_TEMPLATE, color_discrete_sequence=COLORWAY,
    )
    fig7.update_layout(
        height=400, margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis_title="Score",
    )
    st.plotly_chart(fig7, use_container_width=True)

    m1, m2, m3, m4 = st.columns(4)
    best = results["all_results"][results["best_model_name"]]
    for col, (label, key) in zip(
        [m1, m2, m3, m4],
        [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1-Score", "f1_score")],
    ):
        col.markdown(
            f"""
            <div class="metric-card">
                <div class="label">{label}</div>
                <div class="value">{best[key]*100:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Confusion Matrix — " + results["best_model_name"])
    cm = results["confusion_matrix"]
    labels = results["labels"]
    fig8 = go.Figure(
        data=go.Heatmap(
            z=cm, x=labels, y=labels, colorscale=[[0, "#0e1626"], [1, "#22d3ee"]],
            showscale=True, text=cm, texttemplate="%{text}",
        )
    )
    fig8.update_layout(
        height=460, margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Predicted", yaxis_title="Actual", template=PLOTLY_TEMPLATE,
    )
    st.plotly_chart(fig8, use_container_width=True)

    st.markdown("#### Per-Category Classification Report")
    report_df = pd.DataFrame(results["classification_report"]).T
    report_df = report_df[report_df.index.isin(labels)]
    st.dataframe(
        report_df.style.format("{:.3f}").background_gradient(cmap="Blues", axis=0),
        use_container_width=True,
    )
