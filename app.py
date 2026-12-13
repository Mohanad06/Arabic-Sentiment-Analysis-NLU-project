"""
app.py — Phase 5: Streamlit web app for Arabic hotel-review sentiment.

Run from the project folder:
    streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st

# Let Python find our modules inside src/ (predict.py and preprocessing.py).
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from predict import load_model, predict_sentiment  # noqa: E402


@st.cache_resource  # load the model ONCE, not on every button click
def get_model():
    return load_model()


# ---------------------------------------------------------------------------
# Page header
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Arabic Sentiment Analysis", page_icon="🏨")
# Arabic is written right-to-left, so the text box should be too.
st.markdown("<style>textarea { direction: rtl; }</style>", unsafe_allow_html=True)
st.title("Arabic Sentiment Analysis")
st.write(
    "Type an Arabic hotel review and the model will predict whether it is "
    "**Positive** or **Negative**. The model is TF-IDF + Logistic Regression, "
    "trained on the AraReview dataset (about 103K hotel reviews)."
)

# ---------------------------------------------------------------------------
# Load the model (show a clear error instead of crashing)
# ---------------------------------------------------------------------------
try:
    model = get_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

# ---------------------------------------------------------------------------
# Input and prediction
# ---------------------------------------------------------------------------
review_text = st.text_area(
    "Arabic review",
    height=150,
    placeholder="مثال: الفندق نظيف والموظفين محترمين",
)

if st.button("Predict", type="primary"):
    if not review_text.strip():
        st.warning("Please enter a review first.")
    else:
        try:
            label, model_score = predict_sentiment(model, review_text)
        except ValueError as error:  # e.g. no Arabic letters
            st.warning(str(error))
        else:
            if label == "positive":
                st.success("Predicted sentiment: **Positive** 😊")
            else:
                st.error("Predicted sentiment: **Negative** 😞")

            st.metric("Model confidence score", f"{model_score:.1%}")
            st.caption(
                "This is the model's score for the predicted label. It shows how "
                "strongly the model leans to one side; it is **not** a calibrated "
                "probability of being correct."
            )
