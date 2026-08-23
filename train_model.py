"""
train_model.py
----------------
Trains the FINAL spam-detection model (Word TF-IDF + Char TF-IDF + Logistic
Regression) on email.csv and saves the complete pipeline with joblib.

This script uses the exact same preprocessing, split, and model settings as
email_spam_detection.ipynb, so the model used by app.py (Streamlit) is
identical to the one evaluated in the notebook.

Run:
    python train_model.py
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


def main():
    # 1. Load and clean the dataset (same as notebook Section 4)
    df = pd.read_csv("email.csv")
    df = df.dropna(subset=["Category", "Message"]).copy()
    df["Category"] = df["Category"].astype(str).str.strip().str.lower()
    df["Message"] = df["Message"].astype(str)
    df = df[df["Category"].isin(["ham", "spam"])]
    df = df.drop_duplicates(subset=["Message"]).reset_index(drop=True)
    df["Is_Spam"] = (df["Category"] == "spam").astype(int)

    print(f"Cleaned dataset: {df.shape[0]} messages "
          f"({(df['Is_Spam'] == 0).sum()} ham, {(df['Is_Spam'] == 1).sum()} spam)")

    # 2. Train/test split (same random_state as notebook, for consistency)
    X = df["Message"]
    y = df["Is_Spam"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    # 3. Build the FINAL (improved) pipeline: word TF-IDF + char TF-IDF + LogisticRegression
    word_tfidf = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=50000,
    )

    char_tfidf = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
        max_features=50000,
    )

    features = FeatureUnion([("word", word_tfidf), ("char", char_tfidf)])

    final_model = Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    # 4. Train
    print("Training final model...")
    final_model.fit(X_train, y_train)

    # 5. Evaluate (sanity check before saving)
    y_pred = final_model.predict(X_test)
    print("\nFinal Model Performance on Held-out Test Set")
    print("-" * 45)
    print(f"Accuracy : {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(f"Precision: {precision_score(y_test, y_pred) * 100:.2f}%")
    print(f"Recall   : {recall_score(y_test, y_pred) * 100:.2f}%")
    print(f"F1-score : {f1_score(y_test, y_pred) * 100:.2f}%")
    print()
    print(classification_report(y_test, y_pred, target_names=["Genuine", "Spam"]))

    # 6. Save the COMPLETE pipeline (vectorizers + classifier together)
    #    so Streamlit applies the exact same preprocessing at inference time.
    joblib.dump(final_model, "spam_detector.pkl")
    print("Saved trained pipeline to spam_detector.pkl")


if __name__ == "__main__":
    main()
