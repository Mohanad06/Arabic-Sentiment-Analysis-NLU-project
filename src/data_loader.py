"""
data_loader.py — Phase 1: Download, save, load, and explore the AraReview dataset.

Run from the project folder:
    python src/data_loader.py

The first run downloads the dataset from Hugging Face and saves it as a CSV
in data/. Later runs read the local CSV, so no internet is needed.
"""

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
# Path(__file__) is this file (src/data_loader.py); .parent.parent is the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CSV_PATH = DATA_DIR / "arareview.csv"

DATASET_ID = "dralsarrani/AraReview"
REQUIRED_COLUMNS = ["text", "label", "rating"]


# ---------------------------------------------------------------------------
# 1. Download from Hugging Face
# ---------------------------------------------------------------------------
def download_dataset() -> pd.DataFrame:
    """Download AraReview and combine its splits into one DataFrame.

    The dataset on Hugging Face comes already divided into train / validation /
    test. We keep that information in a column called 'original_split', but we
    combine everything so we can check duplicates across the whole dataset.
    """
    # Imported here so the rest of the file still works without the library
    # once the CSV already exists.
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: The 'datasets' library is needed to download the data.")
        print("Install it with:  pip install datasets")
        sys.exit(1)

    print(f"Downloading '{DATASET_ID}' from Hugging Face ...")
    try:
        dataset_dict = load_dataset(DATASET_ID)
    except Exception as error:
        print("ERROR: Could not download the dataset.")
        print("Check your internet connection and the dataset ID.")
        print(f"Details: {error}")
        sys.exit(1)

    split_frames = []
    for split_name, split_data in dataset_dict.items():
        frame = split_data.to_pandas()
        frame["original_split"] = split_name
        split_frames.append(frame)

    return pd.concat(split_frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 2. Save and load the local copy
# ---------------------------------------------------------------------------
def save_dataset(reviews: pd.DataFrame, csv_path: Path = CSV_PATH) -> None:
    """Save the dataset as a UTF-8 CSV file.

    'utf-8-sig' adds a small marker at the start of the file so that Excel
    displays the Arabic text correctly when you open the CSV.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    reviews.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"Saved {len(reviews):,} rows to {csv_path}")


def load_local_dataset(csv_path: Path = CSV_PATH) -> pd.DataFrame:
    """Load the local CSV and make sure it has the columns we need."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {csv_path}\n"
            "Run 'python src/data_loader.py' first to download it."
        )

    reviews = pd.read_csv(csv_path, encoding="utf-8-sig")

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in reviews.columns]
    if missing_columns:
        raise ValueError(f"The CSV is missing required columns: {missing_columns}")

    return reviews


def get_dataset() -> pd.DataFrame:
    """Use the local CSV if it exists; otherwise download and save it."""
    if CSV_PATH.exists():
        print(f"Loading local copy: {CSV_PATH}")
        return load_local_dataset()

    reviews = download_dataset()
    save_dataset(reviews)
    return reviews


# ---------------------------------------------------------------------------
# 3. Exploration (each function answers one question about the data)
# ---------------------------------------------------------------------------
def print_header(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def show_structure(reviews: pd.DataFrame) -> None:
    print_header("1. STRUCTURE")
    print(f"Rows: {len(reviews):,}   Columns: {list(reviews.columns)}")
    print("\nData types:")
    print(reviews.dtypes.to_string())
    print("\nRows per original split:")
    print(reviews["original_split"].value_counts().to_string())


def show_samples(reviews: pd.DataFrame, samples_per_class: int = 3) -> None:
    print_header("2. SAMPLE RECORDS")
    for label_value in sorted(reviews["label"].dropna().unique()):
        print(f"\n--- label = {label_value} ---")
        examples = reviews[reviews["label"] == label_value].sample(
            n=samples_per_class, random_state=42  # fixed seed -> same samples every run
        )
        for _, row in examples.iterrows():
            print(f"[rating={row['rating']}] {row['text']}")


def check_missing_values(reviews: pd.DataFrame) -> None:
    print_header("3. MISSING VALUES")
    print("Missing (NaN) values per column:")
    print(reviews.isna().sum().to_string())

    # A text can be "present" but contain only spaces — that is also useless.
    text_as_string = reviews["text"].fillna("").astype(str)
    empty_texts = (text_as_string.str.strip() == "").sum()
    print(f"\nEmpty or whitespace-only texts: {empty_texts:,}")


def check_duplicates(reviews: pd.DataFrame) -> None:
    print_header("4. DUPLICATES")
    full_row_duplicates = reviews.duplicated(subset=["text", "label"]).sum()
    text_duplicates = reviews.duplicated(subset=["text"]).sum()
    print(f"Duplicate (text + label) rows: {full_row_duplicates:,}")
    print(f"Duplicate texts (ignoring label): {text_duplicates:,}")

    # Same text but different labels = the dataset contradicts itself.
    labels_per_text = reviews.groupby("text")["label"].nunique()
    conflicting_texts = (labels_per_text > 1).sum()
    print(f"Texts that appear with BOTH labels (conflicts): {conflicting_texts:,}")

    # Texts that appear in more than one split -> would leak test data into training.
    splits_per_text = reviews.groupby("text")["original_split"].nunique()
    cross_split_texts = (splits_per_text > 1).sum()
    print(f"Texts appearing in more than one original split: {cross_split_texts:,}")

    print("\nMost repeated texts:")
    print(reviews["text"].value_counts().head(10).to_string())


def show_class_distribution(reviews: pd.DataFrame) -> None:
    print_header("5. CLASS DISTRIBUTION")
    counts = reviews["label"].value_counts()
    percentages = reviews["label"].value_counts(normalize=True) * 100
    summary = pd.DataFrame({"count": counts, "percent": percentages.round(2)})
    print(summary.to_string())

    print("\nLabel vs. rating (how labels relate to star ratings):")
    print(pd.crosstab(reviews["rating"], reviews["label"]).to_string())

    # Bar chart saved for the README / presentation.
    # Labels stay in English because Matplotlib does not draw Arabic correctly.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    sns.countplot(data=reviews, x="label", order=counts.index)
    plt.title("AraReview — Class Distribution")
    plt.xlabel("Sentiment label")
    plt.ylabel("Number of reviews")
    plt.tight_layout()
    figure_path = RESULTS_DIR / "class_distribution.png"
    plt.savefig(figure_path, dpi=120)
    plt.close()
    print(f"\nChart saved to {figure_path}")


def show_text_lengths(reviews: pd.DataFrame) -> None:
    print_header("6. REVIEW LENGTH (in words)")
    word_counts = reviews["text"].fillna("").astype(str).str.split().str.len()
    print(word_counts.describe().round(1).to_string())
    print("\nAverage words per review, by label:")
    print(word_counts.groupby(reviews["label"]).mean().round(1).to_string())


def check_character_patterns(reviews: pd.DataFrame) -> None:
    """Count how many reviews still contain characters that preprocessing
    usually targets. This tells us what the dataset creators already cleaned."""
    print_header("7. WHAT IS ALREADY CLEANED? (reviews containing each pattern)")
    patterns = {
        "Diacritics (tashkeel)": r"[ً-ْ]",
        "Tatweel (ـ)": r"ـ",
        "Alef variants (أ إ آ)": r"[أإآ]",
        "Taa marbuta (ة)": r"ة",
        "Alef maqsura (ى)": r"ى",
        "Repeated Arabic letters (3+)": r"([ء-ي])\1\1",
        "English letters": r"[A-Za-z]",
        "Digits (Arabic or Western)": r"[0-9٠-٩]",
        "URLs": r"http|www\.",
        "Emoji": r"[\U0001F300-\U0001FAFF]",
    }
    text_as_string = reviews["text"].fillna("").astype(str)
    total_reviews = len(reviews)
    for pattern_name, regex in patterns.items():
        matches = text_as_string.str.contains(regex, regex=True).sum()
        print(f"{pattern_name:28s} {matches:>7,}  ({matches / total_reviews:.2%})")


def explore_dataset(reviews: pd.DataFrame) -> None:
    show_structure(reviews)
    show_samples(reviews)
    check_missing_values(reviews)
    check_duplicates(reviews)
    show_class_distribution(reviews)
    show_text_lengths(reviews)
    check_character_patterns(reviews)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Make the Windows terminal print Arabic instead of '????'.
    sys.stdout.reconfigure(encoding="utf-8")

    reviews_df = get_dataset()
    explore_dataset(reviews_df)
