"""
Small helper to train and save two models the Flask app expects:
- models/naive_bayes_model.pkl  (GaussianNB predicting crop numeric IDs)
- models/random_forest_model.pkl (RandomForestClassifier predicting fertilizer IDs)

This script trains lightweight models from the provided CSVs and writes pickles
so you can run `app.py` straight away.

Usage:
    python train_models.py

It requires: pandas, scikit-learn, numpy
"""
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split


BASE_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)


# Same mapping used by app.py to convert numeric prediction -> crop name
crop_dict = {
    1: 'rice', 2: 'maize', 3: 'jute', 4: 'cotton', 5: 'coconut', 6: 'papaya',
    7: 'orange', 8: 'apple', 9: 'muskmelon', 10: 'watermelon', 11: 'grapes',
    12: 'mango', 13: 'banana', 14: 'pomegranate', 15: 'lentil', 16: 'blackgram',
    17: 'mungbean', 18: 'mothbeans', 19: 'pigeonpeas', 20: 'kidneybeans',
    21: 'chickpea', 22: 'coffee'
}

# Invert crop_dict to map crop name -> numeric id used in the app
name_to_crop_id = {name.lower(): idx for idx, name in crop_dict.items()}


def train_crop_model(csv_path):
    df = pd.read_csv(csv_path)
    # ensure expected columns exist
    expected = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'label']
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise RuntimeError(f"Crop CSV is missing columns: {missing}")

    # Map label names to numeric ids compatible with app.py mapping
    labels = df['label'].astype(str).str.lower().str.strip()
    unmapped = set(labels.unique()) - set(name_to_crop_id.keys())
    if unmapped:
        print("Warning: some crop labels are not in the built-in mapping; they will be assigned id 0 and may show as Unknown Crop in the app:", unmapped)

    y = labels.map(lambda s: name_to_crop_id.get(s, 0)).astype(int)
    X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']].values

    clf = GaussianNB()
    clf.fit(X, y)

    out_path = os.path.join(MODELS_DIR, 'naive_bayes_model.pkl')
    with open(out_path, 'wb') as f:
        pickle.dump(clf, f)
    print('Saved crop model to', out_path)


def train_fertilizer_model(csv_path):
    df = pd.read_csv(csv_path)
    # Fertilizer.csv columns seen in repo: Nitrogen,Potassium,Phosphorous,Fertilizer Name
    expected = ['Nitrogen', 'Potassium', 'Phosphorous', 'Fertilizer Name']
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise RuntimeError(f"Fertilizer CSV is missing columns: {missing}")

    # Map fertilizer names to the numeric ids used by app.py's fertilizer_dict
    fert_name_to_id = {
        'Urea': 0,
        'DAP': 1,
        'Fourteen-Thirty Five-Fourteen': 2,
        'Twenty Eight-Twenty Eight': 3,
        'Seventeen-Seventeen-Seventeen': 4,
        'Twenty-Twenty': 5,
        'Ten-Twenty Six-Twenty Six': 6
    }

    names = df['Fertilizer Name'].astype(str).str.strip()
    unmapped = set(names.unique()) - set(fert_name_to_id.keys())
    if unmapped:
        print('Warning: unknown fertilizer names found and mapped to id 0:', unmapped)

    y = names.map(lambda s: fert_name_to_id.get(s, 0)).astype(int)

    # App expects fertilizer features in order [N, P, K]
    # CSV provides Nitrogen,Potassium,Phosphorous -> reorder to Nitrogen,Phosphorous,Potassium
    X = df[['Nitrogen', 'Phosphorous', 'Potassium']].values

    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X, y)

    out_path = os.path.join(MODELS_DIR, 'random_forest_model.pkl')
    with open(out_path, 'wb') as f:
        pickle.dump(clf, f)
    print('Saved fertilizer model to', out_path)


if __name__ == '__main__':
    cwd = BASE_DIR
    crop_csv = os.path.join(cwd, 'Crop_recommendation.csv')
    fert_csv = os.path.join(cwd, 'Fertilizer.csv')

    if not os.path.exists(crop_csv):
        print('Could not find', crop_csv)
    else:
        train_crop_model(crop_csv)

    if not os.path.exists(fert_csv):
        print('Could not find', fert_csv)
    else:
        train_fertilizer_model(fert_csv)
