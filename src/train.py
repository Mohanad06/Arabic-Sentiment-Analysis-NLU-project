"""
train.py — Phase 3: Train a TF-IDF + Logistic Regression sentiment model.

Run from the project folder:
    python src/train.py

Outputs:
    models/sentiment_pipeline.joblib   the trained pipeline (cleaning + TF-IDF + classifier)
    data/test_set.csv                  the held-out test reviews, used ONLY in Phase 4
"""

import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data_loader import load_local_dataset, DATA_DIR
from preprocessing import clean_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "sentiment_pipeline.joblib"
TEST_SET_PATH = DATA_DIR / "test_set.csv"

TEST_SIZE = 0.20      # 20% of reviews are kept aside for testing
RANDOM_STATE = 42     # fixed seed -> the same split every time we run


# ---------------------------------------------------------------------------
# Step 1: Prepare the data
# ---------------------------------------------------------------------------
def remove_duplicates_and_conflicts(reviews: pd.DataFrame) -> pd.DataFrame:
    """Remove repeated reviews and reviews that appear with both labels.

    We compare the CLEANED text, because two reviews that differ only in
    tatweel or Alef form are really the same review.
    """
    reviews = reviews.copy()
    reviews["clean_text"] = reviews["text"].apply(clean_text)
    rows_before = len(reviews)

    # Drop reviews that became empty after cleaning (none expected, but be safe).
    reviews = reviews[reviews["clean_text"] != ""]

    # Same text with two different labels -> we cannot trust either label.
    labels_per_text = reviews.groupby("clean_text")["label"].nunique()
    conflicting_texts = labels_per_text[labels_per_text > 1].index
    reviews = reviews[~reviews["clean_text"].isin(conflicting_texts)]
    rows_after_conflicts = len(reviews)

    # Keep only the first copy of each repeated review.
    reviews = reviews.drop_duplicates(subset="clean_text", keep="first")

    print(f"Rows loaded:                      {rows_before:,}")
    print(f"Removed (conflicting labels):     {rows_before - rows_after_conflicts:,}"
          f"  ({len(conflicting_texts)} distinct texts)")
    print(f"Removed (duplicates):             {rows_after_conflicts - len(reviews):,}")
    print(f"Rows kept for training + testing: {len(reviews):,}")
    return reviews


def split_data(reviews: pd.DataFrame):
    """Stratified split: train and test keep the same positive/negative ratio."""
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        reviews["text"],          # raw text: the pipeline cleans it itself
        reviews["label"],
        test_size=TEST_SIZE,
        stratify=reviews["label"],
        random_state=RANDOM_STATE,
    )
    print(f"\nTraining set: {len(train_texts):,} reviews")
    print(train_labels.value_counts(normalize=True).round(4).to_string())
    print(f"Test set:     {len(test_texts):,} reviews")
    print(test_labels.value_counts(normalize=True).round(4).to_string())
    return train_texts, test_texts, train_labels, test_labels


# ---------------------------------------------------------------------------
# Step 2: Build the model
# ---------------------------------------------------------------------------
def build_pipeline() -> Pipeline:
    """Text -> clean_text -> TF-IDF numbers -> Logistic Regression -> label."""
    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,  # our Phase 2 cleaning runs automatically
        ngram_range=(1, 2),       # single words AND word pairs, e.g. "مش كويس"
        min_df=2,                 # ignore words/pairs seen in only 1 review (typos)
    )
    classifier = LogisticRegression(
        max_iter=1000,            # enough iterations for the solver to converge
        random_state=RANDOM_STATE,
    )
    return Pipeline([
        ("tfidf", vectorizer),
        ("classifier", classifier),
    ])


# ---------------------------------------------------------------------------
# Step 3: Understand what the model learned
# ---------------------------------------------------------------------------
def show_feature_summary(pipeline: Pipeline, train_texts: pd.Series) -> None:
    vectorizer = pipeline.named_steps["tfidf"]
    vocabulary_size = len(vectorizer.vocabulary_)
    print(f"\nTF-IDF vocabulary size (features): {vocabulary_size:,}")
    print(f"Training matrix shape: {len(train_texts):,} reviews x {vocabulary_size:,} features")


def show_top_words(pipeline: Pipeline, top_n: int = 15) -> None:
    """Print the features with the strongest weights in each direction.

    Logistic Regression learns ONE weight per feature. classes_ tells us which
    label is 'class 1': a positive weight pushes towards that label.
    """
    feature_names = pipeline.named_steps["tfidf"].get_feature_names_out()
    classifier = pipeline.named_steps["classifier"]
    weights = classifier.coef_[0]
    negative_label, positive_label = classifier.classes_

    weight_table = pd.DataFrame({"feature": feature_names, "weight": weights})
    strongest = weight_table.sort_values("weight")

    print(f"\nTop {top_n} features pushing towards '{positive_label}':")
    print(strongest.tail(top_n)[::-1].round(3).to_string(index=False))
    print(f"\nTop {top_n} features pushing towards '{negative_label}':")
    print(strongest.head(top_n).round(3).to_string(index=False))


# ---------------------------------------------------------------------------
# Step 4: Save
# ---------------------------------------------------------------------------
def save_outputs(pipeline: Pipeline, test_texts: pd.Series, test_labels: pd.Series) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")

    test_set = pd.DataFrame({"text": test_texts, "label": test_labels})
    test_set.to_csv(TEST_SET_PATH, index=False, encoding="utf-8-sig")
    print(f"Test set saved to {TEST_SET_PATH} (used only in Phase 4)")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # print Arabic in the Windows terminal

    print("=" * 60 + "\n1. PREPARE DATA\n" + "=" * 60)
    reviews = remove_duplicates_and_conflicts(load_local_dataset())
    train_texts, test_texts, train_labels, test_labels = split_data(reviews)

    print("\n" + "=" * 60 + "\n2. TRAIN\n" + "=" * 60)
    pipeline = build_pipeline()
    start_time = time.time()
    pipeline.fit(train_texts, train_labels)   # learns vocabulary + weights from TRAIN only
    print(f"Training finished in {time.time() - start_time:.1f} seconds")

    print("\n" + "=" * 60 + "\n3. WHAT DID IT LEARN?\n" + "=" * 60)
    show_feature_summary(pipeline, train_texts)
    show_top_words(pipeline)

    print("\n" + "=" * 60 + "\n4. SAVE\n" + "=" * 60)
    save_outputs(pipeline, test_texts, test_labels)


if __name__ == "__main__":
    main()
