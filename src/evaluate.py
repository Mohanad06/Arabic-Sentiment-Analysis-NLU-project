"""
evaluate.py — Phase 4: Measure how well the saved model performs on unseen reviews.

Run from the project folder (after train.py):
    python src/evaluate.py

Outputs:
    results/confusion_matrix.png
    results/metrics.txt
"""

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from preprocessing import clean_text
from train import MODEL_PATH, TEST_SET_PATH

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

# Rating-scale words that often appear as the review title (the text before the
# first "."). In Phase 3 we found that these titles almost reveal the label.
RATING_TITLE_WORDS = {
    clean_text(word) for word in
    ["استثنائي", "ممتاز", "رائع", "جيد جدا", "جيد", "مقبول", "ضعيف", "ضعيف جدا", "مخيب للامل"]
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_model_and_test_set():
    """Load the trained pipeline and the held-out test reviews."""
    for required_file in [MODEL_PATH, TEST_SET_PATH]:
        if not required_file.exists():
            raise FileNotFoundError(
                f"Missing file: {required_file}\nRun 'python src/train.py' first."
            )
    model = joblib.load(MODEL_PATH)
    test_set = pd.read_csv(TEST_SET_PATH, encoding="utf-8-sig")
    return model, test_set


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_report(true_labels, predicted_labels, title: str) -> str:
    """Accuracy + precision / recall / F1 per class, as printable text."""
    accuracy = accuracy_score(true_labels, predicted_labels)
    report = classification_report(true_labels, predicted_labels, digits=4)
    return (
        f"{title}\n"
        f"Number of test reviews: {len(true_labels):,}\n"
        f"Accuracy: {accuracy:.4f}\n\n"
        f"{report}"
    )


def save_confusion_matrix(true_labels, predicted_labels, class_names) -> Path:
    """Draw and save the confusion matrix (counts of right and wrong predictions)."""
    matrix = confusion_matrix(true_labels, predicted_labels, labels=class_names)
    print("Confusion matrix (rows = true label, columns = predicted label):")
    print(pd.DataFrame(matrix, index=class_names, columns=class_names).to_string())

    display = ConfusionMatrixDisplay(matrix, display_labels=class_names)
    display.plot(cmap="Blues", values_format=",d")
    plt.title("Confusion Matrix — Test Set")
    plt.tight_layout()
    figure_path = RESULTS_DIR / "confusion_matrix.png"
    plt.savefig(figure_path, dpi=120)
    plt.close()
    print(f"Saved to {figure_path}")
    return figure_path


# ---------------------------------------------------------------------------
# Extra honesty check: does the model rely on rating-scale titles?
# ---------------------------------------------------------------------------
def starts_with_rating_title(text: str) -> bool:
    first_segment = clean_text(text).split(".")[0].strip()
    return first_segment in RATING_TITLE_WORDS


def show_wrong_predictions(test_set: pd.DataFrame, how_many: int = 6) -> None:
    wrong = test_set[test_set["label"] != test_set["predicted"]]
    print(f"Wrong predictions: {len(wrong):,} of {len(test_set):,}\n")
    for _, row in wrong.sample(n=how_many, random_state=42).iterrows():
        print(f"TRUE={row['label']:8s} PRED={row['predicted']:8s} "
              f"score={row['model_score']:.3f} | {row['text'][:150]}")


def print_header(title: str) -> None:
    print("\n" + "=" * 60 + f"\n{title}\n" + "=" * 60)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # print Arabic in the Windows terminal
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model, test_set = load_model_and_test_set()
    class_names = list(model.classes_)

    # Predict every test review. The pipeline cleans the text itself.
    test_set["predicted"] = model.predict(test_set["text"])
    # Score of the predicted class (between 0.5 and 1.0). Not a calibrated probability.
    test_set["model_score"] = model.predict_proba(test_set["text"]).max(axis=1)

    print_header("1. OVERALL RESULTS (full test set)")
    overall_report = compute_report(test_set["label"], test_set["predicted"],
                                    "Full test set")
    print(overall_report)

    print_header("2. CONFUSION MATRIX")
    save_confusion_matrix(test_set["label"], test_set["predicted"], class_names)

    print_header("3. WITH vs WITHOUT rating-scale titles")
    has_title = test_set["text"].apply(starts_with_rating_title)
    with_title = test_set[has_title]
    without_title = test_set[~has_title]
    print(f"Test reviews starting with a rating-scale title: {has_title.sum():,} "
          f"({has_title.mean():.1%})\n")
    with_title_report = compute_report(with_title["label"], with_title["predicted"],
                                       "Subset A: reviews WITH a rating-scale title")
    without_title_report = compute_report(without_title["label"], without_title["predicted"],
                                          "Subset B: reviews WITHOUT a rating-scale title")
    print(with_title_report)
    print(without_title_report)

    print_header("4. EXAMPLES OF MISTAKES")
    show_wrong_predictions(test_set)

    metrics_path = RESULTS_DIR / "metrics.txt"
    metrics_path.write_text(
        "\n\n".join([overall_report, with_title_report, without_title_report]),
        encoding="utf-8",
    )
    print(f"\nAll metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
