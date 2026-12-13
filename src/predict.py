"""
predict.py — Load the saved model and predict the sentiment of one review.

Used by app.py. Can also be run from the project folder:
    python src/predict.py "الفندق نظيف والموظفين محترمين"
"""

import sys
from pathlib import Path

import joblib

# The saved pipeline refers to preprocessing.clean_text, so Python must be able
# to import 'preprocessing' when the model is loaded. Importing it here makes
# sure of that.
from preprocessing import has_arabic_text  # noqa: F401  (also needed by joblib.load)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "sentiment_pipeline.joblib"


def load_model(model_path: Path = MODEL_PATH):
    """Load the trained pipeline from disk (no retraining)."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            "Run 'python src/train.py' first."
        )
    return joblib.load(model_path)


def predict_sentiment(model, review_text: str):
    """Return (label, model_score) for one review.

    model_score is the model's score for the predicted label (0.5 to 1.0).
    It is NOT a calibrated probability.
    Raises ValueError if the review has no Arabic text.
    """
    if not has_arabic_text(review_text):
        raise ValueError("Please enter a review that contains Arabic text.")

    label = model.predict([review_text])[0]
    class_scores = model.predict_proba([review_text])[0]
    model_score = float(class_scores.max())
    return label, model_score


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        print('Usage: python src/predict.py "<Arabic review>"')
        sys.exit(1)

    sentiment_model = load_model()
    predicted_label, score = predict_sentiment(sentiment_model, sys.argv[1])
    print(f"Prediction: {predicted_label}  (model score: {score:.3f})")
