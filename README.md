# Sentiment Analysis Using Sentence Embeddings

A comprehensive sentiment analysis project that leverages sentence embeddings and machine learning classifiers to classify tweet sentiments as **positive**, **negative**, or **neutral**.

---

## 📋 Overview

This project performs end-to-end sentiment classification on a Twitter dataset (`Tweets.csv`). It uses **SentenceTransformers** to generate dense semantic embeddings of tweet text, which are then fed into classification models (Logistic Regression and XGBoost) for sentiment prediction.

---

## 📁 Dataset

| Column | Description |
|---|---|
| `textID` | Unique identifier for each tweet |
| `text` | Full tweet text |
| `selected_text` | Key phrase driving the sentiment |
| `sentiment` | Label: `positive`, `negative`, or `neutral` |

- **Total samples:** ~27,480 tweets
- **Classes:** 3 (positive, negative, neutral)

---

## 🔧 Features

- **Data Loading & Cleaning** – Loads the dataset and drops rows with null `text` or `sentiment`
- **Exploratory Data Analysis (EDA)**
  - Sentiment distribution bar chart
  - Tweet length histogram
  - Word clouds for positive and negative tweets
- **Sentence Embeddings** – Uses `SentenceTransformer` to encode tweets into dense vectors
- **Classification Models**
  - Logistic Regression
  - XGBoost (`XGBClassifier`)
- **Evaluation** – Classification report, confusion matrix, and accuracy score

---

## 🛠️ Requirements

Install all dependencies via:

```bash
pip install sentence-transformers xgboost wordcloud
```

Additional standard libraries used:

```
pandas, numpy, matplotlib, seaborn, scikit-learn
```

---

## 🚀 How to Run

1. Place `Tweets.csv` in the same directory as the notebook.
2. Open `Sentiment_Embedding_Projects.ipynb` in **Jupyter Notebook** or **Google Colab**.
3. Run all cells sequentially.

> **Note:** This notebook was originally developed on Google Colab. The first cell installs all required packages automatically.

---

## 📊 Workflow

```
Load Dataset (Tweets.csv)
        ↓
Clean Data (drop nulls)
        ↓
EDA (distribution plots, word clouds)
        ↓
Encode Tweets → Sentence Embeddings
        ↓
Train/Test Split
        ↓
Train Classifiers (Logistic Regression, XGBoost)
        ↓
Evaluate (Accuracy, Confusion Matrix, Report)
```

---

## 📦 Key Libraries

| Library | Purpose |
|---|---|
| `sentence-transformers` | Pre-trained transformer-based sentence encoders |
| `scikit-learn` | Logistic Regression, train/test split, metrics |
| `xgboost` | Gradient boosted tree classifier |
| `wordcloud` | Visualizing frequent words per sentiment class |
| `matplotlib` / `seaborn` | Plotting and visualization |

---

## 📝 Notes

- The `SentenceTransformer` model encodes each tweet into a fixed-length dense vector capturing semantic meaning beyond simple bag-of-words approaches.
- Word clouds are generated from the top 5,000 tweets per sentiment class.
- Embeddings are computed in batches (859 batches processed in the sample run).
