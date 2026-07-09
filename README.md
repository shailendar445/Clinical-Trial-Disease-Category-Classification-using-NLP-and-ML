# Clinical Trial Disease Category Classification

NLP + Machine Learning pipeline that classifies clinical trial brief summaries into disease categories, with a Streamlit app for live prediction and analysis.

## Dataset
60,337 real clinical trial records across 8 disease categories: Breast Cancer, Type 2 Diabetes, Covid-19, Anxiety, Chronic Obstructive Pulmonary Disease, Rheumatoid Arthritis, Glaucoma, Sickle Cell Anemia.

## Pipeline
1. `preprocess.py` — text cleaning, stopword removal, lemmatization
2. `train.py` — TF-IDF vectorization, trains Logistic Regression, Linear SVM, Naive Bayes, Random Forest; saves best model + metrics + EDA summary
3. `app.py` — Streamlit app (Predict / EDA / Model Performance tabs)

## Results
Best model: **Linear SVM — 94.4% accuracy, 94.4% F1-score**

| Model | Accuracy | F1-Score |
|---|---|---|
| Linear SVM | 94.4% | 94.4% |
| Logistic Regression | 94.2% | 94.2% |
| Random Forest | 91.8% | 91.7% |
| Multinomial Naive Bayes | 89.7% | 89.7% |

## Run locally
```bash
pip install streamlit scikit-learn pandas plotly joblib nltk
python train.py      # regenerates models/ and data/ artifacts (needs raw CSV)
streamlit run app.py
```

## Files
- `models/` — trained model, TF-IDF vectorizer, label encoder, results.json
- `data/` — processed dataset, EDA summary json
