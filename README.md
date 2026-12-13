<div align="center">

# 🏨 Arabic Sentiment Analysis

**Classifying Arabic hotel reviews as Positive or Negative with TF-IDF and Logistic Regression**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://arabic-sentiment-analysis-nlu-project.streamlit.app/)

**🔗 Live demo: [arabic-sentiment-analysis-nlu-project.streamlit.app](https://arabic-sentiment-analysis-nlu-project.streamlit.app/)**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-AraReview%20(105K)-yellow?logo=huggingface&logoColor=white)

</div>

---

## 📌 Overview

This project is a **Natural Language Understanding (NLU)** mini-project that predicts the sentiment of an Arabic hotel review. You type a review into a web app, and the model returns **Positive** or **Negative** together with a confidence score.

The focus is on a **simple, transparent, and honestly evaluated** pipeline: every step, from data exploration to deployment, can be explained and reproduced.

<div align="center">
  <img src="assets/app_screenshot.jpg" alt="Streamlit app screenshot" width="650">
</div>

### ✨ Highlights

| | |
|---|---|
| 🎯 **Task** | Binary sentiment classification (Positive / Negative) |
| 📚 **Data** | 103,505 Arabic hotel reviews after de-duplication |
| 🧹 **Preprocessing** | Lightweight Arabic normalization that keeps negation words |
| 🤖 **Model** | TF-IDF (word unigrams + bigrams) → Logistic Regression |
| 📊 **Accuracy** | **93.93%** on 20,701 unseen reviews (**90.42%** without rating-scale titles) |
| 🖥️ **Interface** | Streamlit web app that loads the saved model (no retraining) — [try it live](https://arabic-sentiment-analysis-nlu-project.streamlit.app/) |

---

## 📑 Table of Contents

1. [Problem Statement](#-problem-statement)
2. [How It Works](#%EF%B8%8F-how-it-works)
3. [Dataset](#-dataset)
4. [Preprocessing](#-preprocessing)
5. [Model](#-model)
6. [Training](#%EF%B8%8F-training)
7. [Evaluation](#-evaluation)
8. [Project Structure](#-project-structure)
9. [Getting Started](#-getting-started)
10. [Deploying to Streamlit Community Cloud](#%EF%B8%8F-deploying-to-streamlit-community-cloud)
11. [Limitations & Future Work](#%EF%B8%8F-limitations--future-work)
12. [Acknowledgments](#-acknowledgments)

---

## ❓ Problem Statement

Hotels receive thousands of written reviews, and reading them manually is slow. The goal is a system that **understands the opinion** expressed in an Arabic review and labels it automatically.

Sentiment analysis is an **NLU task** because the output is a *meaning* (the writer's opinion), not a surface feature of the text. The same words can express opposite opinions: "كويس" (good) vs. "مش كويس" (not good). We frame the problem as **supervised text classification**: the model learns from reviews whose sentiment is already known.

---

## ⚙️ How It Works

```
 ┌────────────────┐   ┌────────────────┐   ┌────────────────┐   ┌────────────────┐
 │  Load dataset  │ → │    Explore     │ → │   Preprocess   │ → │ Stratified     │
 │ (Hugging Face) │   │ (dups, balance)│   │ (Arabic norm.) │   │ 80/20 split    │
 └────────────────┘   └────────────────┘   └────────────────┘   └───────┬────────┘
                                                                        │
 ┌────────────────┐   ┌────────────────┐   ┌────────────────┐           │
 │ Streamlit app  │ ← │    Evaluate    │ ← │ Train TF-IDF + │ ←─────────┘
 │ (loads model)  │   │ (P, R, F1, CM) │   │ LogisticRegr.  │
 └────────────────┘   └────────────────┘   └────────────────┘
```

---

## 📚 Dataset

| | |
|---|---|
| **Source** | [`dralsarrani/AraReview`](https://huggingface.co/datasets/dralsarrani/AraReview) on Hugging Face |
| **Columns** | `text` (string), `label` (`"positive"` / `"negative"`), `rating` (integer) |
| **Size** | 105,466 reviews (shipped as train 84,372 / validation 10,547 / test 10,547) |

### Exploration findings (`src/data_loader.py`)

| Check | Result |
|---|---|
| Missing values | 0 in every column, 0 empty texts |
| Class balance | 52,733 positive / 52,733 negative (exactly 50 / 50) |
| Label vs. rating | ratings 1–2 → negative, 4–5 → positive, **no 3-star reviews** |
| Duplicate (text + label) rows | 1,895 |
| Texts appearing with **both** labels | 12 |
| Texts shared across the original splits | 304 (potential leakage) |
| Review length | median 16 words (min 2, max 614); negative reviews are longer on average (27.7 vs. 19.6 words) |

<div align="center">
  <img src="results/class_distribution.png" alt="Class distribution" width="420">
</div>

### ⚠️ Dataset limitations

- **Pre-cleaned by its authors.** We measured that the text already has **no** diacritics, **no** أ / إ / آ, **no** ة, **no** ى, and no English letters, URLs or emoji. These normalizations were done by the dataset creators, **not** by this project. Some words are also joined without a space (e.g. "ممتازالافطار"), which we did not fix.
- **Labels come from star ratings**, so `rating` would leak the answer. It is **never** used as a model input.
- **Neutral (3-star) reviews are excluded**, so the model always chooses Positive or Negative, even for mixed reviews.
- **Rating-scale titles.** Many reviews begin with a title such as "استثنائي." (exceptional) or "مخيب للامل." (disappointing) that almost reveals the label (see [Evaluation](#-evaluation)).
- **Dialect.** Most text is Gulf Arabic or MSA; Egyptian expressions are rare.

---

## 🧹 Preprocessing

`clean_text()` in [`src/preprocessing.py`](src/preprocessing.py) applies these steps in order:

| Step | Example | Purpose |
|---|---|---|
| Invalid input → `""` | `None`, NaN, `123` → `""` | Prevents crashes |
| Remove diacritics | جَمِيل → جميل | Users may type tashkeel; the dataset has none |
| Remove tatweel | جميـــل → جميل | Decoration only |
| Normalize Alef | أ / إ / آ / ٱ → ا | One spelling per word |
| Taa marbuta | نظيفة → نظيفه | Match the dataset's spelling |
| Alef maqsura | على → علي | Match the dataset's spelling |
| Reduce 3+ repeated letters | سيييييء → سيء | Merge stretched spellings |
| Normalize whitespace | multiple spaces / new lines → one space | Clean tokenization |

**Deliberately not done:**
- **Stopword removal.** Stopword lists contain the negations **لا** and **ما**; the trained model gives "لا" a weight of −8.3, so negation clearly carries sentiment.
- **Stemming.** It adds complexity and can merge words with different meanings.
- **Punctuation removal.** The TF-IDF tokenizer already ignores punctuation.

**Measured impact:**
- Preprocessing changes only **4.14%** of dataset reviews (4,368 of 105,466), because the data was already normalized.
- Its main role is to bring **user input** into the same spelling style as the training data.

**Repeated-letter rule:** collapsing to *one* letter turns **89.8%** of stretched words into a word that already exists in the dataset, versus **49.1%** when collapsing to two letters. Known exceptions: "مممتاز" → "متاز", "لللاسف" → "لاسف".

---

## 🤖 Model

A single scikit-learn `Pipeline`:

```python
Pipeline([
    ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), min_df=2)),
    ("classifier", LogisticRegression(max_iter=1000)),
])
```

- **TF-IDF** turns each review into a sparse vector. A word scores high when it is frequent in *this* review (TF) but rare across *all* reviews (IDF).
  - `ngram_range=(1, 2)` adds word pairs, so phrases such as "لا انصح" and "غير جيد" become features.
  - `min_df=2` drops features that appear in only one review, which are mostly typos.
- **Logistic Regression** learns one weight per feature, sums *feature × weight*, and applies a sigmoid to get a score between 0 and 1. A score above 0.5 means Positive.
- Putting `clean_text` **inside** the pipeline guarantees identical preprocessing during training and prediction.

**Strongest learned features:**

| Towards Positive | Weight | Towards Negative | Weight |
|---|---:|---|---:|
| جيد | 20.6 | ضعيف | −20.9 |
| استثنائي | 18.7 | مخيب | −12.2 |
| رائع | 16.1 | سيئه | −11.9 |
| ممتاز | 15.4 | غير | −11.1 |
| جيد جدا | 6.9 | لا | −8.3 |

---

## 🏋️ Training

[`src/train.py`](src/train.py) does the following:

1. Loads the local copy of the dataset (105,466 rows).
2. Removes 88 rows whose text appears with both labels (12 distinct texts) and 1,873 duplicates, comparing *cleaned* text. This leaves **103,505 rows**.
3. Makes a **stratified 80/20 split** with `random_state=42`:

   | Set | Reviews | Negative | Positive |
   |---|---:|---:|---:|
   | Training | 82,804 | 50.19% | 49.81% |
   | Test | 20,701 | 50.19% | 49.81% |

4. Fits the pipeline on the training set only. This produces **191,465 TF-IDF features** and takes about 15 seconds on a laptop CPU.
5. Saves the pipeline to `models/sentiment_pipeline.joblib`.

Re-running the script reproduces exactly the same split and results.

---

## 📊 Evaluation

[`src/evaluate.py`](src/evaluate.py) scores the saved model on the **20,701 held-out test reviews**.

### Classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.9449 | 0.9336 | 0.9392 | 10,390 |
| Positive | 0.9339 | 0.9451 | 0.9395 | 10,311 |
| **Accuracy** | | | **0.9393** | **20,701** |

### Confusion matrix

<div align="center">
  <img src="results/confusion_matrix.png" alt="Confusion matrix" width="420">
</div>

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| **True Negative** | 9,700 | 690 |
| **True Positive** | 566 | 9,745 |

### Robustness check: rating-scale titles

44.1% of test reviews begin with a rating-scale word (استثنائي، ممتاز، رائع، جيد جدا، جيد، مقبول، ضعيف، ضعيف جدا، مخيب للامل) that almost reveals the label. We therefore also report results separately for reviews with and without such a title:

| Test subset | Reviews | Accuracy | Macro F1 |
|---|---:|---:|---:|
| With a rating-scale title | 9,134 | 0.9838 | 0.9837 |
| **Without** a rating-scale title | 11,567 | **0.9042** | **0.9040** |
| All | 20,701 | 0.9393 | 0.9393 |

**Interpretation:**
- Both classes perform almost equally (F1 ≈ 0.94), and the two error types are close (690 vs. 566), so the model is not biased toward one class.
- Part of the overall score comes from the title shortcut. **About 90% is the realistic estimate for free text typed by users.**
- The title list is used only for this analysis, never for training.

### Typical errors

- **Mixed reviews:** e.g. "the location is good" followed by a list of complaints.
- **Questionable labels:** e.g. "عادي ... الاثاث قديم" is labeled positive because it has a 4-star rating.
- **Negation inside positive reviews:** e.g. "لا يوجد" ("nothing I disliked").
- **Low scores on mistakes:** most wrong predictions have a model score of about 0.55–0.61, so the model is usually unsure when it is wrong.

Full numbers are in [`results/metrics.txt`](results/metrics.txt).

---

## 📁 Project Structure

```
├── app.py                         # Streamlit web interface
├── src/
│   ├── data_loader.py             # download, cache, and explore the dataset
│   ├── preprocessing.py           # Arabic text normalization
│   ├── train.py                   # de-duplicate, split, train, save
│   ├── evaluate.py                # metrics, confusion matrix, robustness check
│   └── predict.py                 # load the model and predict one review
├── models/
│   └── sentiment_pipeline.joblib  # trained pipeline (used by the app)
├── results/
│   ├── class_distribution.png
│   ├── confusion_matrix.png
│   └── metrics.txt
├── assets/
│   └── app_screenshot.jpg
├── requirements.txt
└── README.md
```

> The `data/` folder is **not** included in the repository because of its size (~33 MB). It is recreated automatically by `src/data_loader.py` and `src/train.py`.

---

## 🚀 Getting Started

### Prerequisites

- Python **3.12**
- Internet access on the first run only, to download the dataset

### 1. Clone and install

```bash
git clone https://github.com/Mohanad06/Arabic-Sentiment-Analysis-NLU-project.git
cd Arabic-Sentiment-Analysis-NLU-project
pip install -r requirements.txt
```

### 2. Run the app (uses the included trained model)

```bash
streamlit run app.py
```

Then open <http://localhost:8501>.

### 3. Reproduce everything from scratch (optional)

Downloading the dataset needs one extra library that the app itself does not use:

```bash
pip install datasets
python src/data_loader.py     # download the dataset to data/ and print the exploration report
python src/preprocessing.py   # show before/after cleaning examples
python src/train.py           # train and save models/sentiment_pipeline.joblib
python src/evaluate.py        # write metrics and the confusion matrix to results/
```

### Command-line prediction

```bash
python src/predict.py "الفندق نظيف والموظفين محترمين"
# Prediction: positive  (model score: 0.900)
```

> **About the confidence score:** this is the model's score for the predicted label (50–100%). It shows how strongly the model leans to one side, but it is **not** a calibrated probability of being correct.

> **Windows tip:** if `pip install datasets` fails with a file-in-use error, run `pip install --user datasets`.

---

## ☁️ Deploying to Streamlit Community Cloud

1. Push this repository to GitHub. The trained model in `models/` must be included.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Choose the repository and branch, and set the **main file path** to `app.py`.
4. Under **Advanced settings**, choose **Python 3.12** (recommended; 3.14 also works).
5. Click **Deploy**. Streamlit installs `requirements.txt` and serves the app.

The app only **loads** the saved model and never retrains it. `requirements.txt` contains only what the app needs, and `scikit-learn` is pinned to the version used for training so the saved model loads correctly.

---

## ⚠️ Limitations & Future Work

**Limitations**
- **Bag-of-words model.** It has no real understanding of context. For example, "أنصح" (I recommend) alone leans negative, because in the data it usually appears in "لا انصح" (I don't recommend).
- **Two classes only.** There is no neutral class.
- **Dialect.** The model is weaker on Egyptian dialect; "مش كويس خالص" is classified as negative with a score of only 0.599.
- **Title shortcut.** Part of the test accuracy comes from rating-scale titles.

**Possible improvements**
- Hyperparameter tuning with cross-validation.
- Character n-grams to handle spelling variants.
- A neutral class built from 3-star reviews.
- Arabic transformer models such as AraBERT.

---

## 🙏 Acknowledgments

- Dataset: [AraReview](https://huggingface.co/datasets/dralsarrani/AraReview) by **dralsarrani** on Hugging Face.
- Built with [scikit-learn](https://scikit-learn.org), [pandas](https://pandas.pydata.org), [Matplotlib](https://matplotlib.org), [Seaborn](https://seaborn.pydata.org), and [Streamlit](https://streamlit.io).
- Developed as a university project for a Natural Language Understanding course.
