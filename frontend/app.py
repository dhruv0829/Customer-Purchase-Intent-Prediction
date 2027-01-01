"""One frontend application for real-time and full-session prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.api_client import global_features, lime_explanation, score_with_shap  # noqa: E402

st.set_page_config(page_title="Purchase Intent", page_icon="🛍️", layout="wide")
st.markdown(
    """
<style>
.block-container {max-width: 1180px; padding-top: 1.5rem;}
.hero {padding: 1.6rem 1.8rem; border-radius: 16px; color: #fff;
background: linear-gradient(120deg,#13263d,#287386); margin-bottom: 1rem;}
.hero h1 {color:#fff; margin:0 0 .35rem 0;}
.hero p {color:#e1f1f4; margin:0;}
</style>
<div class="hero"><h1>🛍️ Purchase Intent</h1>
<p>One application, two scoring moments, two matching saved models.</p></div>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def sessions() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "ecommerce_sessions.csv")


@st.cache_data
def metrics() -> list[dict]:
    return json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))


@st.cache_data
def latest_training_comparison() -> pd.DataFrame | None:
    path = ROOT / "reports" / "experiments" / "model_comparison_latest.csv"
    return pd.read_csv(path) if path.is_file() else None


def session_form(mode: str) -> dict | None:
    """Render a mode-specific form and return a submitted session."""
    with st.form(f"{mode}_session_form"):
        left, middle, right = st.columns(3)
        with left:
            administrative = st.number_input("Administrative pages", 0, 100, 2)
            administrative_duration = st.number_input(
                "Administrative time (sec)", 0.0, 10000.0, 35.0
            )
            informational = st.number_input("Informational pages", 0, 100, 1)
            informational_duration = st.number_input("Informational time (sec)", 0.0, 10000.0, 20.0)
            product_related = st.number_input("Product pages", 0, 500, 18)
            product_duration = st.number_input("Product page time (sec)", 0.0, 30000.0, 510.0)
        with middle:
            bounce = st.number_input("Bounce rate", 0.0, 1.0, 0.02, step=0.001, format="%.4f")
            exit_rate = st.number_input("Exit rate", 0.0, 1.0, 0.04, step=0.001, format="%.4f")
            special_day = st.select_slider(
                "Special day proximity", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], value=0.0
            )
            if mode == "full_session":
                page_values = st.number_input("PageValues", 0.0, 1000.0, 12.5, step=0.5)
            month = st.selectbox(
                "Month",
                ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
                index=8,
            )
        with right:
            operating_system = st.selectbox("Operating system code", list(range(1, 9)), index=1)
            browser = st.selectbox("Browser code", list(range(1, 14)), index=1)
            region = st.selectbox("Region code", list(range(1, 10)))
            traffic_type = st.selectbox("Traffic type code", list(range(1, 21)), index=1)
            visitor = st.selectbox("Visitor type", ["Returning_Visitor", "New_Visitor", "Other"])
            weekend = st.checkbox("Weekend session")
        submitted = st.form_submit_button(
            "Score with this model", type="primary", use_container_width=True
        )
    if not submitted:
        return None
    row = {
        "Administrative": administrative,
        "Administrative_Duration": administrative_duration,
        "Informational": informational,
        "Informational_Duration": informational_duration,
        "ProductRelated": product_related,
        "ProductRelated_Duration": product_duration,
        "BounceRates": bounce,
        "ExitRates": exit_rate,
        "SpecialDay": special_day,
        "Month": month,
        "OperatingSystems": operating_system,
        "Browser": browser,
        "Region": region,
        "TrafficType": traffic_type,
        "VisitorType": visitor,
        "Weekend": weekend,
    }
    if mode == "full_session":
        row["PageValues"] = page_values
    return row


def show_prediction(mode: str, row: dict) -> None:
    try:
        with st.spinner("Scoring the session and calculating SHAP values…"):
            result, shap_result = score_with_shap(mode, row)
    except RuntimeError as exc:
        st.error(str(exc))
        return
    st.subheader("Prediction")
    a, b, c = st.columns(3)
    a.metric("Estimated purchase probability", f"{result['purchase_probability']:.1%}")
    b.metric("Saved decision threshold", f"{result['threshold']:.3f}")
    c.metric("Model", result["model_variant"].replace("_", " ").title())
    st.progress(min(max(result["purchase_probability"], 0.0), 1.0))
    if result["predicted_purchase"]:
        st.success("Purchase flagged at this model's saved threshold.")
    else:
        st.info("Purchase not flagged at this model's saved threshold.")
    st.caption(
        f"Likelihood description: {result['likelihood_band']}. This is not a calibrated confidence estimate."
    )
    st.markdown("**SHAP local explanation**")
    if shap_result["status"] == "ok":
        contribution_frame = pd.DataFrame(shap_result["contributions"])
        contribution_frame["direction"] = contribution_frame["contribution"].map(
            lambda value: "Pushes toward purchase" if value > 0 else "Pushes away from purchase"
        )
        st.plotly_chart(
            px.bar(
                contribution_frame.sort_values("contribution"),
                x="contribution",
                y="feature",
                color="direction",
                orientation="h",
                color_discrete_map={
                    "Pushes toward purchase": "#1b8a72",
                    "Pushes away from purchase": "#d36b5d",
                },
                title=shap_result["method"],
            ).add_vline(x=0, line_color="#56616f", line_width=1),
            use_container_width=True,
        )
        st.caption(
            "Positive contribution pushes the model output toward purchase; negative contribution pushes away."
        )
    else:
        st.warning(f"SHAP explanation unavailable: {shap_result['status']}")
    with st.expander("Independent LIME explanation"):
        try:
            with st.spinner("Calculating local LIME explanation…"):
                lime_result = lime_explanation(mode, row)
        except RuntimeError as exc:
            st.warning(str(exc))
            return
        if lime_result["status"] == "ok":
            st.dataframe(
                pd.DataFrame(lime_result["contributions"]),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.warning(f"LIME explanation unavailable: {lime_result['status']}")


with st.sidebar:
    st.title("Purchase Intent")
    st.caption("Session scoring and model insights")
    nav = st.radio(
        "Project sections",
        [
            "Overview",
            "Real-time prediction",
            "Full-session prediction",
            "Funnel & cohorts",
            "Model comparison",
            "Explainability",
            "System metrics",
        ],
    )
    st.divider()
    st.caption("Real-time uses the model without PageValues. Full-session requires PageValues.")

if nav == "Overview":
    data = sessions()
    report = metrics()
    st.subheader("Project overview")
    st.write(
        "This project estimates whether a shopping session ends in a purchase. The two prediction interfaces correspond to different feature availability moments."
    )
    st.info(
        "PageValues may become available later in a visit. Use Real-time prediction before it is available; use Full-session prediction when it is available."
    )
    cols = st.columns(3)
    cols[0].metric("Sessions", f"{len(data):,}")
    cols[1].metric("Purchase rate", f"{data['Converted'].mean():.1%}")
    cols[2].metric("Input features", "17")
    st.markdown("**Recorded holdout evaluation**")
    st.dataframe(
        pd.DataFrame(report)[
            ["variant", "pr_auc", "roc_auc", "purchase_precision", "purchase_recall", "purchase_f1"]
        ],
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "Evaluation metrics are historical holdout results. Thresholds maximize development-set F1, not business profit."
    )
elif nav == "Real-time prediction":
    st.subheader("Real-time session scoring")
    st.write(
        "Uses the saved model trained without PageValues. This interface does not request or send PageValues."
    )
    row = session_form("realtime")
    if row is not None:
        show_prediction("realtime", row)
elif nav == "Full-session prediction":
    st.subheader("Full-session scoring")
    st.write(
        "Uses the separate saved model trained with PageValues. Enter PageValues when it is available for this session."
    )
    row = session_form("full_session")
    if row is not None:
        show_prediction("full_session", row)
elif nav == "Funnel & cohorts":
    data = sessions()
    st.subheader("Funnel and cohort analytics")
    c1, c2, c3 = st.columns(3)
    c1.metric("Sessions", f"{len(data):,}")
    c2.metric("Purchases", f"{int(data['Converted'].sum()):,}")
    c3.metric("Purchase rate", f"{data['Converted'].mean():.1%}")
    by_month = data.groupby("Month", as_index=False).agg(
        sessions=("Converted", "size"), purchases=("Converted", "sum")
    )
    by_month["purchase_rate"] = by_month["purchases"] / by_month["sessions"]
    st.plotly_chart(
        px.bar(
            by_month,
            x="Month",
            y="purchase_rate",
            hover_data=["sessions", "purchases"],
            title="Purchase rate by month",
        ),
        use_container_width=True,
    )
    by_visitor = data.groupby("VisitorType", as_index=False).agg(
        sessions=("Converted", "size"), purchase_rate=("Converted", "mean")
    )
    st.plotly_chart(
        px.bar(
            by_visitor,
            x="VisitorType",
            y="purchase_rate",
            hover_data=["sessions"],
            title="Purchase rate by visitor type",
        ),
        use_container_width=True,
    )
    st.caption("These are descriptive cohort rates and do not show causal effects.")
elif nav == "Model comparison":
    st.subheader("Saved model comparison")
    frame = pd.DataFrame(metrics()).rename(
        columns={
            "variant": "Model variant",
            "pr_auc": "PR-AUC",
            "roc_auc": "ROC-AUC",
            "purchase_precision": "Purchase precision",
            "purchase_recall": "Purchase recall",
            "purchase_f1": "Purchase F1",
            "threshold": "Threshold",
        }
    )
    st.dataframe(frame, hide_index=True, use_container_width=True)
    st.bar_chart(frame.set_index("Model variant")[["PR-AUC", "ROC-AUC", "Purchase F1"]])
    st.caption(
        "PageValues model is intended for later-session scoring; this comparison is not a like-for-like early-session deployment claim."
    )
    trained_comparison = latest_training_comparison()
    st.divider()
    st.subheader("Six-classifier training run")
    if trained_comparison is None:
        st.info(
            "No six-classifier run is recorded yet. Run `uv run python -m ml.train` to create a comparison; this does not replace the supplied app models."
        )
    else:
        st.dataframe(trained_comparison, hide_index=True, use_container_width=True)
        st.plotly_chart(
            px.bar(
                trained_comparison,
                x="model",
                y="pr_auc",
                color="variant",
                barmode="group",
                hover_data=["purchase_precision", "purchase_recall", "purchase_f1", "threshold"],
                title="Six-classifier holdout PR-AUC by PageValues variant",
            ),
            use_container_width=True,
        )
        st.caption(
            "These results come from the latest local training run; check its run ID files under reports/experiments/."
        )
elif nav == "Explainability":
    st.subheader("Global SHAP feature importance")
    mode_label = st.selectbox(
        "Model variant", ["Real-time (without PageValues)", "Full-session (with PageValues)"]
    )
    mode = "realtime" if mode_label.startswith("Real") else "full_session"
    try:
        with st.spinner("Summarizing SHAP values on a fixed sample…"):
            result = global_features(mode)
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()
    if result["status"] == "ok":
        frame = pd.DataFrame(result["items"])
        st.plotly_chart(
            px.bar(
                frame.head(12).sort_values("importance"),
                x="importance",
                y="feature",
                orientation="h",
                title=f"Mean absolute SHAP value · {mode_label}",
            ),
            use_container_width=True,
        )
        st.caption("Feature importance describes model behavior, not causality.")
    else:
        st.warning(f"Global SHAP unavailable: {result['status']}")
    st.markdown(
        "Local SHAP and LIME explanations are available after scoring a session in either prediction interface."
    )
elif nav == "System metrics":
    st.subheader("System and performance metrics")
    st.dataframe(pd.DataFrame(metrics()), hide_index=True, use_container_width=True)
    st.markdown("**Runtime design**")
    st.write(
        "The application loads existing artifacts only. It does not retrain at startup or during prediction. When API_BASE_URL is configured, the frontend sends predictions and explanations to the API."
    )
    st.write(
        "Likelihood bands are descriptive probability ranges, not calibration or confidence claims. No personal identifiers are collected by the demo."
    )
