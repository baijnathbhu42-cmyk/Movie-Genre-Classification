# 🎬 Movie Genre Classification

A machine learning project that predicts a movie's **genre** from its **plot summary** using classical NLP techniques (TF-IDF) combined with supervised learning models. The best-performing model is deployed as an interactive **Streamlit** web application.

---

## 📌 Project Overview

Given a short textual description (plot summary) of a movie, this project classifies it into one of several predefined genres (e.g., drama, comedy, thriller, horror, documentary, etc.).

The pipeline covers the full ML lifecycle:

1. Data loading and exploratory data analysis (EDA)
2. Text cleaning and preprocessing (NLP)
3. Feature extraction using **TF-IDF**
4. Model training and comparison (Naive Bayes, Logistic Regression, Linear SVM)
5. Hyperparameter tuning with **GridSearchCV**
6. Model persistence with **Joblib**
7. Deployment via a **Streamlit** web app

---

## 📂 Project Structure

```
Movie-Genre-Classification/
│
├── data/
│   ├── test_data_solution.txt
│   ├── test_data.txt
│   └── train_data.txt
│
├── images/
│   ├── genre_distribution.png
│   ├── plot_length_distribution.png
│   ├── top_20_genres.png
│   ├── top_trigrams.png
│   ├── top_words.png
│   └── wordcloud.png
│
├── models/
│   ├── genre_classifier.pkl
│   └── tfidf_vectorizer.pkl
│
├── notebooks/
│   └── Movie_Genre_Classification.ipynb
│
├── venv/
├── .gitignore
├── app.py
├── requirements.txt
└── README.md
```

---

## 🗃️ Dataset

The dataset consists of movie records with the following columns:

| Column        | Description                          |
|---------------|---------------------------------------|
| `ID`          | Unique movie identifier                |
| `TITLE`       | Movie title                            |
| `GENRE`       | Target label (movie genre)             |
| `DESCRIPTION` | Plot summary used as the model input   |

Files used (located in `data/`):

- `train_data.txt` — Labeled training data (title, genre, plot)
- `test_data.txt` — Unlabeled test data (title, plot)
- `test_data_solution.txt` — Ground-truth genres for the test set

---

## 📊 Exploratory Data Analysis

The following visuals were generated during EDA (stored in `images/`):

| File                          | Description                              |
|--------------------------------|-------------------------------------------|
| `genre_distribution.png`       | Distribution of movies across genres      |
| `plot_length_distribution.png` | Distribution of plot summary lengths      |
| `top_20_genres.png`            | Top 20 most frequent genres                |
| `top_words.png`                | Most frequent words across plot summaries |
| `top_trigrams.png`             | Most frequent word trigrams                |
| `wordcloud.png`                | Word cloud of plot summary text            |

---

## 🧹 Text Preprocessing

Each plot summary is cleaned using the following steps before vectorization:

1. Lowercasing
2. Removal of HTML tags
3. Removal of URLs
4. Removal of digits
5. Removal of punctuation
6. Whitespace normalization
7. Tokenization (`nltk.word_tokenize`)
8. Stopword removal
9. Lemmatization (`WordNetLemmatizer`)

This exact function is reused in the Streamlit app to ensure consistency between training and inference.

---

## 🧠 Feature Extraction

**TF-IDF Vectorization** was selected as the final feature extraction method:

- `max_features = 5000`
- `ngram_range = (1, 2)`
- `stop_words = "english"`

A `CountVectorizer` was also evaluated for comparison but TF-IDF was selected for final modeling.

---

## 🤖 Models Evaluated

| Model                     | Notes                          |
|---------------------------|---------------------------------|
| Multinomial Naive Bayes   | Baseline model                  |
| Logistic Regression       | `max_iter=1000`                 |
| **Linear SVM**             | **Best performing model**       |

The **Linear SVM** was selected as the best model based on accuracy, precision, recall, and F1-score, and was further optimized using `GridSearchCV` over:

```python
param_grid = {
    "C": [0.1, 1, 10],
    "loss": ["hinge", "squared_hinge"]
}
```

The tuned model was evaluated using:
- Accuracy
- Precision (weighted)
- Recall (weighted)
- F1-score (weighted)
- Classification report
- Confusion matrix

---

## 💾 Model Artifacts

The final trained model and vectorizer are saved using `joblib`:

- `models/genre_classifier.pkl` — Tuned Linear SVM classifier
- `models/tfidf_vectorizer.pkl` — Fitted TF-IDF vectorizer

---

## 🚀 Running the App

### 1. Clone the repository
```bash
git clone <repository-url>
cd Movie-Genre-Classification
```

### 2. Create a virtual environment (optional but recommended)
```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Ensure model artifacts are in place
Place the following files inside the `models/` directory:
- `genre_classifier.pkl`
- `tfidf_vectorizer.pkl`

### 5. Launch the Streamlit app
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## 🖥️ App Usage

1. Enter a movie plot summary in the text area.
2. Click **Predict Genre**.
3. The predicted genre is displayed instantly.
4. If the input is empty, a warning is shown prompting you to enter text.

---

## 🛠️ Tech Stack

- **Python**
- **scikit-learn** — model training and evaluation
- **NLTK** — text preprocessing (tokenization, stopwords, lemmatization)
- **Joblib** — model serialization
- **Streamlit** — web application framework
- **Pandas / NumPy** — data handling
- **Matplotlib / Seaborn / WordCloud** — exploratory data analysis (notebook only)

---

## 📈 Results Summary

The tuned Linear SVM model achieved the best overall performance among the models evaluated, outperforming both Multinomial Naive Bayes and Logistic Regression across all weighted metrics (accuracy, precision, recall, and F1-score). Full metrics, the classification report, and confusion matrix are available in the notebook (`notebooks/Movie_Genre_Classification.ipynb`).

---

## 📄 License

This project is for educational and portfolio purposes.
