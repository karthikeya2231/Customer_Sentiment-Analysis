from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.agent import generate_business_insights
from src.analytics import calculate_summary, clean_review_text, detect_negative_themes, extract_sample_negative_reviews
from src.model import ModelLoadError, load_model_and_tokenizer
from src.predictor import predict_sentiment, predict_sentiment_batch

APP_TITLE = "AI Customer Sentiment & Business Insights"
MODEL_METRICS = {"Accuracy": 93.88, "Precision": 94.20, "Recall": 93.52, "F1 Score": 93.86}
PREFERRED_COLUMNS = ["review", "text", "review_text", "comment", "feedback"]
MAX_UPLOAD_ROWS = 50000
BATCH_SIZE = 32

st.set_page_config(page_title=APP_TITLE, page_icon="💬", layout="wide")


@st.cache_resource(show_spinner="Loading local sentiment model...")
def get_cached_model():
    return load_model_and_tokenizer()


def safe_select_review_column(df: pd.DataFrame) -> Optional[str]:
    available_columns = list(df.columns)
    for preferred in PREFERRED_COLUMNS:
        if preferred in available_columns:
            return preferred
    return available_columns[0] if len(available_columns) == 1 else None


def plot_sentiment_distribution(summary_df: pd.DataFrame):
    if summary_df.empty:
        return None
    counts = summary_df["sentiment"].astype(str).str.upper().value_counts().reindex(["POSITIVE", "NEGATIVE"], fill_value=0)
    fig = go.Figure(data=[go.Bar(x=counts.index.tolist(), y=counts.values.tolist(), marker_color=["#2E8B57", "#C0392B"])])
    fig.update_layout(title="Sentiment Distribution", yaxis_title="Number of Reviews", xaxis_title="Sentiment", height=360)
    return fig


def plot_sentiment_percentages(summary: dict):
    fig = go.Figure(data=[go.Bar(x=["Positive", "Negative"], y=[summary["positive_percentage"], summary["negative_percentage"]], marker_color=["#2E8B57", "#C0392B"])])
    fig.update_layout(title="Positive vs Negative Percentage", yaxis_title="Percentage", xaxis_title="Sentiment", height=360)
    return fig


def plot_confidence_distribution(df: pd.DataFrame):
    if df.empty or "confidence" not in df.columns:
        return None
    fig = go.Figure(data=[go.Histogram(x=df["confidence"], nbinsx=20, marker_color="#1F77B4")])
    fig.update_layout(title="Confidence Distribution", xaxis_title="Confidence (%)", yaxis_title="Count", height=360)
    return fig


def render_metric_cards(summary: dict):
    cols = st.columns(4)
    metrics = [
        ("Total Reviews", summary["total_reviews"]),
        ("Positive", summary["positive_reviews"]),
        ("Negative", summary["negative_reviews"]),
        ("Avg Confidence", f"{summary['average_confidence']:.2f}%"),
    ]
    for column, (label, value) in zip(cols, metrics):
        column.metric(label, value)


def analyze_uploaded_csv(uploaded_file) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception:
        st.error("The uploaded file could not be read as a valid CSV. Please check the file format and try again.")
        return None

    if df.empty:
        st.error("The CSV file is empty. Please upload a file with at least one review.")
        return None

    if len(df) > MAX_UPLOAD_ROWS:
        st.error(f"The CSV is too large for this demo app. Please upload a file with {MAX_UPLOAD_ROWS:,} rows or fewer.")
        return None

    return df


def single_review_tab(model_resources):
    st.subheader("Single Review")
    st.write("Enter one customer review to classify its sentiment with the locally trained DistilBERT model.")
    review_text = st.text_area("Enter a customer review", height=160, placeholder="Type a customer review here...")

    if st.button("Analyze Review", type="primary"):
        try:
            result = predict_sentiment(review_text, resources=model_resources)
        except ModelLoadError as exc:
            st.error(str(exc))
            return

        if result.get("error"):
            st.warning(result["error"])
            return

        sentiment = result["sentiment"]
        confidence = result["confidence"]
        color = "#2E8B57" if sentiment == "POSITIVE" else "#C0392B"

        col1, col2 = st.columns(2)
        col1.markdown(
            f"<div style='padding:1rem;border-radius:12px;border:1px solid {color};'><h3 style='margin:0;color:{color};'>{sentiment}</h3><p style='margin:0;'>Predicted sentiment</p></div>",
            unsafe_allow_html=True,
        )
        col2.metric("Confidence", f"{confidence:.2f}%")
        st.info("Confidence is the model's output score for the predicted class, not a guarantee of correctness.")


def batch_analysis_tab(model_resources):
    st.subheader("Batch Analysis")
    st.write("Upload a CSV file with customer reviews and analyze them in batches.")
    uploaded_file = st.file_uploader("Upload customer reviews CSV", type=["csv"])

    if not uploaded_file:
        st.info("Upload a CSV to see sentiment analytics, complaint themes, and downloadable results.")
        return

    df = analyze_uploaded_csv(uploaded_file)
    if df is None:
        return

    review_column = safe_select_review_column(df)
    if review_column is None:
        selected = st.selectbox("Select the review column", options=list(df.columns))
    else:
        st.success(f"Using review column: {review_column}")
        selected = review_column
        if len(df.columns) > 1 and selected not in PREFERRED_COLUMNS:
            selected = st.selectbox("Select the review column", options=list(df.columns), index=list(df.columns).index(review_column))

    if st.button("Run Batch Analysis", key="batch_analyze", type="primary"):
        working_df = df.copy()
        working_df["review"] = working_df[selected].apply(clean_review_text)
        if selected != "review" and selected in working_df.columns:
            working_df = working_df.drop(columns=[selected])
        working_df = working_df[working_df["review"] != ""]

        if working_df.empty:
            st.error("The selected column does not contain any usable review text.")
            return

        with st.spinner("Analyzing reviews in batches..."):
            try:
                predictions = predict_sentiment_batch(working_df["review"].tolist(), batch_size=BATCH_SIZE, resources=model_resources)
            except ModelLoadError as exc:
                st.error(str(exc))
                return

        predicted_df = pd.DataFrame(predictions)
        working_df = working_df.reset_index(drop=True)
        working_df["sentiment"] = predicted_df["sentiment"]
        working_df["confidence"] = predicted_df["confidence"].round(2)

        summary = calculate_summary(working_df)
        render_metric_cards(summary)

        sentiment_fig = plot_sentiment_distribution(working_df)
        if sentiment_fig:
            st.plotly_chart(sentiment_fig, use_container_width=True)
        st.plotly_chart(plot_sentiment_percentages(summary), use_container_width=True)
        confidence_fig = plot_confidence_distribution(working_df)
        if confidence_fig:
            st.plotly_chart(confidence_fig, use_container_width=True)

        negative_reviews = working_df[working_df["sentiment"].astype(str).str.upper() == "NEGATIVE"]
        themes = detect_negative_themes(negative_reviews["review"].tolist())

        st.markdown("### Top Customer Complaint Themes")
        if themes:
            for theme, count in themes[:10]:
                st.write(f"{theme} — {count} mentions")
        else:
            st.info("No recurring complaint theme was detected from the negative reviews.")

        output_df = working_df[["review", "sentiment", "confidence"]].copy()
        csv_bytes = output_df.to_csv(index=False).encode("utf-8")
        st.download_button(label="Download analyzed CSV", data=csv_bytes, file_name="analyzed_customer_reviews.csv", mime="text/csv")

        st.markdown("### Sample Negative Reviews")
        sample_negative_reviews = extract_sample_negative_reviews(working_df)
        if sample_negative_reviews:
            for review in sample_negative_reviews:
                st.write(f"- {review}")
        else:
            st.info("No negative reviews were found in this batch.")

        st.session_state["batch_results"] = {
            "summary": summary,
            "themes": themes,
            "samples": sample_negative_reviews,
            "dataframe": working_df,
        }


def business_insights_tab():
    st.subheader("Business Insights")
    stored = st.session_state.get("batch_results")
    if not stored:
        st.info("Run batch analysis first to generate business insights from real review data.")
        return

    summary = stored["summary"]
    themes = stored["themes"]
    samples = stored["samples"]
    insights = generate_business_insights(summary, themes, samples)

    for title, value in insights.items():
        with st.expander(title, expanded=(title == "Situation")):
            st.write(value)

    st.markdown("### Summary")
    render_metric_cards(summary)

    st.markdown("### Top Complaint Themes")
    if themes:
        theme_df = pd.DataFrame(themes[:10], columns=["theme", "mentions"])
        st.dataframe(theme_df, use_container_width=True, hide_index=True)
    else:
        st.info("No complaint theme data is available yet.")

    st.markdown("### Example Negative Reviews")
    if samples:
        for review in samples:
            st.write(f"- {review}")
    else:
        st.info("No negative review samples are available yet.")


def model_performance_tab():
    st.subheader("Model Performance")
    st.write("DistilBERT was fine-tuned on a 20,000-review training subset and evaluated on a 5,000-review test subset.")

    metrics_columns = st.columns(4)
    for column, (metric_name, metric_value) in zip(metrics_columns, MODEL_METRICS.items()):
        column.metric(metric_name, f"{metric_value:.2f}%")

    performance_fig = go.Figure(data=[go.Bar(x=list(MODEL_METRICS.keys()), y=list(MODEL_METRICS.values()), marker_color=["#1F77B4", "#2E8B57", "#FF7F0E", "#C0392B"])])
    performance_fig.update_layout(title="Saved DistilBERT Evaluation Metrics", yaxis_title="Percentage", xaxis_title="Metric", height=420)
    st.plotly_chart(performance_fig, use_container_width=True)

    st.info("These results were produced from your Colab training run and are displayed here as fixed model-performance information.")


def render_sidebar(model_resources):
    st.sidebar.title("Project Overview")
    st.sidebar.write("This app uses a locally trained DistilBERT sentiment model stored in models/sentiment_model.")
    st.sidebar.caption("No paid API is required. No retraining happens inside Streamlit.")
    if model_resources is None:
        st.sidebar.error("Model could not be loaded. Check that models/sentiment_model contains the trained files.")
    else:
        st.sidebar.success("Local model loaded successfully")



def main():
    st.title(APP_TITLE)
    st.subheader("Analyze customer feedback using a fine-tuned DistilBERT model.")

    try:
        model_resources = get_cached_model()
    except ModelLoadError as exc:
        model_resources = None
        st.error(str(exc))

    render_sidebar(model_resources)

    tab_single, tab_batch, tab_insights, tab_performance = st.tabs(["Single Review", "Batch Analysis", "Business Insights", "Model Performance"])

    with tab_single:
        single_review_tab(model_resources)

    with tab_batch:
        batch_analysis_tab(model_resources)

    with tab_insights:
        business_insights_tab()

    with tab_performance:
        model_performance_tab()


if __name__ == "__main__":
    main()
