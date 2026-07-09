import json
import joblib
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

from preprocess import clean_text

RAW_PATH = '/mnt/user-data/uploads/clinical_trials_raw_patient2trial_conditions.csv'
MODELS_DIR = '/home/claude/clinical_project/models'
DATA_DIR = '/home/claude/clinical_project/data'

print('Loading dataset...')
df = pd.read_csv(RAW_PATH, usecols=['source_condition_query', 'nct_id', 'brief_summary', 'conditions', 'overall_status', 'phase'])
print('Raw shape:', df.shape)

df = df.dropna(subset=['brief_summary', 'source_condition_query'])
df = df.drop_duplicates(subset=['nct_id'])
df = df.rename(columns={'source_condition_query': 'disease_category'})
df['disease_category'] = df['disease_category'].str.strip().str.title()
print('After cleaning shape:', df.shape)

print('Cleaning text (this may take a minute)...')
df['clean_summary'] = df['brief_summary'].apply(clean_text)
df = df[df['clean_summary'].str.len() > 0]

df.to_csv(f'{DATA_DIR}/processed_clinical_trials.csv', index=False)
print('Saved processed dataset:', df.shape)

le = LabelEncoder()
y = le.fit_transform(df['disease_category'])
X_text = df['clean_summary']

X_train, X_test, y_train, y_test = train_test_split(X_text, y, test_size=0.2, random_state=42, stratify=y)

vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=3, max_df=0.9)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, n_jobs=-1),
    'Linear SVM': LinearSVC(max_iter=2000),
    'Multinomial Naive Bayes': MultinomialNB(),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=40, n_jobs=-1, random_state=42),
}

results = {}
trained_models = {}

for name, model in models.items():
    print(f'Training {name}...')
    model.fit(X_train_tfidf, y_train)
    preds = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average='weighted', zero_division=0)
    rec = recall_score(y_test, preds, average='weighted', zero_division=0)
    f1 = f1_score(y_test, preds, average='weighted', zero_division=0)
    results[name] = {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1_score': f1}
    trained_models[name] = model
    print(f'{name} -> acc: {acc:.4f}, f1: {f1:.4f}')

best_name = max(results, key=lambda k: results[k]['f1_score'])
best_model = trained_models[best_name]
print('Best model:', best_name)

best_preds = best_model.predict(X_test_tfidf)
cm = confusion_matrix(y_test, best_preds)
report = classification_report(y_test, best_preds, target_names=le.classes_, output_dict=True, zero_division=0)

joblib.dump(best_model, f'{MODELS_DIR}/best_model.joblib')
joblib.dump(vectorizer, f'{MODELS_DIR}/vectorizer.joblib')
joblib.dump(le, f'{MODELS_DIR}/label_encoder.joblib')

with open(f'{MODELS_DIR}/results.json', 'w') as f:
    json.dump({
        'best_model_name': best_name,
        'all_results': results,
        'confusion_matrix': cm.tolist(),
        'labels': le.classes_.tolist(),
        'classification_report': report,
        'n_samples': int(len(df)),
        'n_train': int(len(X_train)),
        'n_test': int(len(X_test)),
    }, f, indent=2)

category_counts = df['disease_category'].value_counts().to_dict()

top_keywords = {}
for cat in le.classes_:
    subset = df[df['disease_category'] == cat]['clean_summary']
    words = ' '.join(subset).split()
    common = Counter(words).most_common(15)
    top_keywords[cat] = common

with open(f'{DATA_DIR}/eda_summary.json', 'w') as f:
    json.dump({
        'category_counts': category_counts,
        'top_keywords': top_keywords,
        'avg_summary_length': df.groupby('disease_category')['clean_summary'].apply(lambda x: x.str.split().str.len().mean()).to_dict(),
        'phase_distribution': df['phase'].fillna('NOT SPECIFIED').value_counts().to_dict(),
        'status_distribution': df['overall_status'].fillna('UNKNOWN').value_counts().to_dict(),
    }, f, indent=2)

print('All artifacts saved.')
