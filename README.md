# 📧 Email Spam Detector

### Machine Learning-Based Spam Email Classification

> 🛡️ **Catches 91% of spam. Keeps genuine emails safe.**
> Built, benchmarked, and deployed as a working Streamlit application.

🚀 **Live Demo:** [spam-email-detector-adnan.streamlit.app](https://spam-email-detector-adnan.streamlit.app/)

---

## 🎯 The Problem

Spam isn't just annoying — it can be the entry point for phishing scams, fake prize notifications, malicious links, and other unwanted messages.

Traditional keyword-based filters struggle because spammers constantly change their wording, use spelling variations, and disguise common spam patterns.

Instead of relying on hardcoded rules, this project uses **Machine Learning and NLP** to learn patterns directly from labeled message data and classify unseen messages as **Spam** or **Genuine (Ham)**.

---

## 🧠 The Approach

To measure whether the improvements actually work, two models are trained and evaluated on the **same cleaned dataset and test split**.

| | 🧪 Baseline | 🚀 Final Model |
|---|---|---|
| **Features** | TF-IDF | Word TF-IDF + Character TF-IDF |
| **Word Features** | TF-IDF | Unigrams + Bigrams |
| **Character Features** | — | 3–5 Character N-grams |
| **Classifier** | Multinomial Naive Bayes | Logistic Regression |
| **Class Handling** | Standard | `class_weight="balanced"` |
| **Goal** | Establish a baseline | Improve spam detection |

The baseline is a strong, lightweight starting point for text classification — but it revealed an important weakness: **it was missing too many actual spam messages.**

The final model was designed to fix exactly that.

---

## 📊 The Results

| Metric | 🧪 Baseline | 🚀 Final Model | Improvement |
|---|---:|---:|---:|
| **Accuracy** | 95.09% | **98.39%** | ⬆️ +3.30 |
| **Precision** | 100.00% | 95.63% | ⬇️ −4.37 |
| **Recall** | 60.42% | **91.15%** | 🚀 **+30.73** |
| **F1-score** | 75.32% | **93.33%** | ⬆️ +18.01 |

### 🏆 The Most Important Improvement: Recall

The baseline achieved **100% precision** — when it called something spam, it was always right.

But there was a major downside:

> ⚠️ The baseline was missing almost **4 out of every 10 actual spam messages.**

That's a serious weakness for a spam detector. The final model makes a small trade-off in precision to achieve a **massive improvement in recall**:

**60.42% → 91.15%**

In other words, the final model catches **more than 9 out of 10 actual spam messages**, while still maintaining strong accuracy, precision, and F1-score across the board.

---

## ⚙️ What Makes the Final Model Better?

The improvement doesn't come from changing the dataset or generating synthetic samples — it comes from a **richer representation of the message itself**.

### 1️⃣ Word TF-IDF — Unigrams + Bigrams

Instead of looking only at individual words, the model also learns short word combinations.

For example, single words like `free`, `prize`, `claim` become phrase-level patterns like `free entry`, `claim prize`, `limited offer` — giving the model more contextual information to recognize spam-style phrasing.

### 2️⃣ Character TF-IDF — 3–5 Character N-grams

Character-level features let the model look inside words instead of treating every word as one indivisible unit. This helps catch:

- 🔤 Spelling variations
- 🕵️ Obfuscated text
- 🔗 URL-like patterns
- 🔄 Common spam-term variations (e.g. `win`, `w1n`, `cl@im`, `fr33`)

### 3️⃣ Logistic Regression + Balanced Class Weights

The dataset contains far more genuine messages than spam. Instead of duplicating or synthetically generating samples, the final classifier uses `class_weight="balanced"` — making it pay more attention to the minority spam class during training.

---

## 🔍 Confusion Matrix (Test Set)

| | Predicted Genuine | Predicted Spam |
|---|---:|---:|
| **Actually Genuine** | 1,348 ✅ | 8 ⚠️ |
| **Actually Spam** | 17 🚨 | 175 ✅ |

Out of 1,548 test messages, the model correctly classified **1,523**:

- 🚨 175 spam messages correctly detected
- ⚠️ Only 17 spam messages missed
- ✅ 1,348 genuine messages correctly identified
- ⚠️ Only 8 genuine messages incorrectly flagged as spam

**ROC-AUC: 0.991** — indicating very strong separation between spam and genuine messages across classification thresholds.

---

## 🗂️ Project Contents

| File | Purpose |
|---|---|
| 📊 `email.csv` | Dataset containing 5,572 labeled messages |
| 🧪 `email_spam_detection.py` | Full pipeline: EDA → baseline → final model → evaluation → plots |
| 🤖 `train_model.py` | Trains the final model and saves it |
| 💾 `spam_detector.pkl` | Saved, ready-to-use trained model |
| 🌐 `app.py` | Streamlit application for real-time prediction |
| 📦 `requirements.txt` | Required Python dependencies |
| 📖 `PROJECT_GUIDE.md` | Sample emails, Q&A, and presentation guidance |

---

## 🔄 End-to-End Workflow

```
📊 Dataset
    │
    ▼
🧹 Data Cleaning
    │
    ▼
✂️ Train / Test Split
    │
    ├─────────────────────┐
    ▼                     ▼
🧪 Baseline           🚀 Improved
TF-IDF +              Word TF-IDF +
Naive Bayes           Character TF-IDF
                          │
                          ▼
                   Logistic Regression
                          │
             ┌────────────┴────────────┐
             ▼                         ▼
        🚨 SPAM                  ✅ GENUINE
```

---

## 🌐 Try the Application

The trained model is deployed through a simple Streamlit interface:

👉 **Live App:** [https://spam-email-detector-adnan.streamlit.app/](https://spam-email-detector-adnan.streamlit.app/)

### Run Locally

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. (Optional) Retrain the model**
```bash
python train_model.py
```
This generates `spam_detector.pkl`. The trained model is already included in the project, so retraining is optional.

**3. Launch the app**
```bash
streamlit run app.py
```

Then paste any message into the app and let the model classify it.

**Example input:**
> "Congratulations! You've won a free prize. Click here to claim your reward."

**Output:**
```
🚨 SPAM
Confidence: XX.XX%
```

The confidence score is generated directly from the trained model — nothing is hardcoded.

---

## 🔬 Run the Full Analysis

To see the complete machine learning pipeline — EDA, baseline evaluation, final model evaluation, confusion matrix, ROC curve, and performance visualizations:

```bash
python email_spam_detection.py
```

Generated plots are saved inside the `plots/` directory.

---

## 🛠️ Tech Stack

| Technology | Role |
|---|---|
| 🐍 Python | Core programming language |
| 🐼 Pandas | Data processing |
| 🔢 NumPy | Numerical operations |
| 🤖 Scikit-learn | Machine learning & NLP |
| 📝 TF-IDF | Text feature extraction |
| 📊 Matplotlib / Seaborn | Visualization |
| 💾 Joblib | Model persistence |
| 🌐 Streamlit | Web application |

---

## 📁 Project Structure

```
Email-Spam-Detection/
│
├── email.csv                    # Dataset
├── email_spam_detection.py      # EDA + training + evaluation
├── train_model.py               # Train & save final model
├── app.py                       # Streamlit application
├── spam_detector.pkl            # Saved trained model
├── plots/                       # Generated visualizations
├── requirements.txt
├── PROJECT_GUIDE.md
└── README.md
```

---

## 🔮 Where This Could Go Next

- 🧠 **Explainable AI** — highlight the words/patterns driving each spam prediction
- 📦 **Batch classification** — upload a CSV and classify thousands of messages at once
- 🔗 **Suspicious URL detection** — flag potentially dangerous links within messages
- 🎣 **Phishing-specific detection** — extend beyond general spam to targeted phishing
- 🔄 **Continuous retraining** — periodically retrain as spam tactics evolve
- 🧪 **More model experiments** — try SVM, gradient boosting, or transformer-based approaches

---

## 💡 Key Takeaway

This project isn't just about chasing a high accuracy score — it demonstrates a complete ML workflow:

**Raw Data → Cleaning → Feature Engineering → Baseline → Improvement → Evaluation → Selection → Deployment**

The biggest lesson: **accuracy alone doesn't tell the whole story.**

The baseline already hit 95.09% accuracy, but its 60.42% recall meant it was missing too much spam. By improving the feature representation and using balanced Logistic Regression, the final model reached **91.15% recall** and **93.33% F1-score**, while *increasing* accuracy to **98.39%**.

| | 🧪 Baseline | 🚀 Final Model |
|---|---:|---:|
| Accuracy | 95.09% | **98.39%** |
| Recall | 60.42% | **91.15%** |

That's the difference between a model that looks good on paper and one that actually catches the messages you care about.

---

<div align="center">

**📧 Paste It. 🔍 Analyze It. 🛡️ Stay Protected.**

Built with Python • NLP • Machine Learning • Scikit-learn • Streamlit

</div>