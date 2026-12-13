"""
preprocessing.py — Phase 2: Simple Arabic text normalization.

Goal: make different spellings of the same word look identical, so the model
treats them as one feature. We do NOT remove words, because small words such
as "لا" (no) and "ما" (not) carry sentiment.

The SAME function (clean_text) must be used for training and for prediction.
If training text and user text are cleaned differently, the model will not
recognize the user's words.

Run from the project folder to see before/after examples:
    python src/preprocessing.py
"""

import re

# ---------------------------------------------------------------------------
# Regular expressions, compiled once so they are fast on 100K reviews
# ---------------------------------------------------------------------------
# Tashkeel: fathatan ... sukun (U+064B–U+0652) and the small superscript Alef (U+0670).
DIACRITICS_PATTERN = re.compile(r"[ً-ْٰ]")
TATWEEL = "ـ"  # the stretching character "ـ" as in "جميـــل"
ALEF_VARIANTS_PATTERN = re.compile(r"[أإآٱ]")
# The same Arabic letter repeated 3 or more times, e.g. "سيييييئه".
REPEATED_LETTER_PATTERN = re.compile(r"([ء-ي])\1{2,}")
WHITESPACE_PATTERN = re.compile(r"\s+")
ARABIC_LETTER_PATTERN = re.compile(r"[ء-ي]")


# ---------------------------------------------------------------------------
# One small function per operation (easy to test and to explain)
# ---------------------------------------------------------------------------
def remove_diacritics(text: str) -> str:
    """'جَمِيل' -> 'جميل'"""
    return DIACRITICS_PATTERN.sub("", text)


def remove_tatweel(text: str) -> str:
    """'جميـــل' -> 'جميل'"""
    return text.replace(TATWEEL, "")


def normalize_alef(text: str) -> str:
    """'أحسن' / 'إقامة' / 'آخر' -> 'احسن' / 'اقامة' / 'اخر'"""
    return ALEF_VARIANTS_PATTERN.sub("ا", text)


def normalize_taa_marbuta(text: str) -> str:
    """'نظيفة' -> 'نظيفه'  (the dataset is written this way)"""
    return text.replace("ة", "ه")


def normalize_alef_maqsura(text: str) -> str:
    """'على' -> 'علي'  (the dataset is written this way)"""
    return text.replace("ى", "ي")


def reduce_repeated_letters(text: str) -> str:
    """'سيييييئه' -> 'سيئه'

    Only 3+ repeats are reduced, so normal double letters like 'ممتاز' or
    'الله' are not touched.

    Measured on AraReview: reducing to ONE letter turns 89.8% of stretched
    word occurrences into a word that already exists in the dataset; reducing
    to TWO letters only 49.1%. Known exceptions where a real double letter is
    lost: 'مممتاز' -> 'متاز', 'لللاسف' -> 'لاسف', 'التقيييم' -> 'التقيم'.
    """
    return REPEATED_LETTER_PATTERN.sub(r"\1", text)


def normalize_whitespace(text: str) -> str:
    """Turn tabs, new lines and multiple spaces into one space."""
    return WHITESPACE_PATTERN.sub(" ", text).strip()


# ---------------------------------------------------------------------------
# The main function used everywhere (training, evaluation, app)
# ---------------------------------------------------------------------------
def clean_text(text) -> str:
    """Apply all normalization steps in a fixed order.

    Invalid input (None, NaN, numbers) becomes an empty string instead of
    crashing the program.
    """
    if not isinstance(text, str):
        return ""

    text = remove_diacritics(text)
    text = remove_tatweel(text)
    text = normalize_alef(text)
    text = normalize_taa_marbuta(text)
    text = normalize_alef_maqsura(text)
    text = reduce_repeated_letters(text)
    text = normalize_whitespace(text)
    return text


def has_arabic_text(text) -> bool:
    """True if the text contains at least one Arabic letter.

    Useful in the app: a review like '!!!' or 'good' has nothing the model
    was trained on, so we should warn the user instead of predicting.
    """
    return isinstance(text, str) and bool(ARABIC_LETTER_PATTERN.search(text))


# ---------------------------------------------------------------------------
# Demonstration: before / after examples
# ---------------------------------------------------------------------------
def show_handwritten_examples() -> None:
    """Text written the way a real user would type it in the app."""
    examples = [
        "الغُرْفَةُ نَظِيفَةٌ جِدًّا",          # diacritics + taa marbuta
        "الفندق جميـــــل والموقع رائع",          # tatweel
        "أفضل إقامة في آخر رحلة",               # Alef variants
        "سيييييء جداااا ولا أنصح به",            # repeated letters + negation
        "المطعم على   البحر\n\nوالخدمة   ممتازة",  # alef maqsura + messy spaces
        "مش كويس خالص",                          # Egyptian negation: must stay intact
    ]
    print("=" * 60)
    print("A. USER-STYLE EXAMPLES")
    print("=" * 60)
    for original in examples:
        print(f"BEFORE: {original!r}")
        print(f"AFTER : {clean_text(original)!r}\n")

    print("Invalid inputs:")
    for bad_input in [None, float("nan"), 123, "   ", "!!!"]:
        print(f"  {bad_input!r:8} -> clean_text = {clean_text(bad_input)!r:6}"
              f"  has_arabic_text = {has_arabic_text(bad_input)}")


def show_dataset_impact() -> None:
    """How much does preprocessing change the actual training data?"""
    # Imported here so preprocessing.py itself does not depend on the dataset.
    from data_loader import load_local_dataset

    reviews = load_local_dataset()
    cleaned = reviews["text"].apply(clean_text)
    changed_mask = cleaned != reviews["text"]

    print("=" * 60)
    print("B. EFFECT ON THE REAL DATASET")
    print("=" * 60)
    print(f"Reviews changed by preprocessing: {changed_mask.sum():,} "
          f"of {len(reviews):,} ({changed_mask.mean():.2%})")
    print(f"Reviews empty after cleaning: {(cleaned == '').sum():,}\n")

    for index in reviews[changed_mask].sample(n=4, random_state=42).index:
        print(f"BEFORE: {reviews.at[index, 'text']}")
        print(f"AFTER : {cleaned.at[index]}\n")


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")  # print Arabic in the Windows terminal

    show_handwritten_examples()
    show_dataset_impact()
