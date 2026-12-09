"""Prepare the Week 8 demonstration artifacts with genuine PhiUSIIL test records.

Run locally: python prepare_demo.py --csv PhiUSIIL_Phishing_URL_Dataset.csv
Uses the Week 4 preprocessing pipeline and Week 6 Random Forest specification.
"""
import argparse
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from capstone_model_optimization import load_data, pipeline, SEED


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('--csv', required=True)
    arg.add_argument('--out', default='demo_assets')
    arg.add_argument('--tuning-file', default='optimization_results/tuning_parameters.json')
    args = arg.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, y, raw = load_data(args.csv)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.20, stratify=y, random_state=SEED)
    model = pipeline(RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=2,
                                             n_jobs=-1, random_state=SEED), features=True)
    tuning_path = Path(args.tuning_file)
    tuning = {}
    if tuning_path.is_file():
        doc = json.loads(tuning_path.read_text(encoding='utf-8'))
        tuning = doc.get('Random Forest tuned + engineered', {}).get('params', {})
        if tuning:
            model.set_params(**tuning)
    model.fit(Xtr, ytr)
    predicted = model.predict_proba(Xte)[:, 1]
    labels = (predicted >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, labels, labels=[0, 1]).ravel()
    results = {'accuracy': float(accuracy_score(yte, labels)), 'precision': float(precision_score(yte, labels)),
               'recall': float(recall_score(yte, labels)), 'f1': float(f1_score(yte, labels)),
               'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
               'test_rows': int(len(Xte)), 'train_rows': int(len(Xtr)),
               'dataset_rows': int(len(X)), 'predictor_count': int(X.shape[1]),
               'training_seed': SEED, 'threshold': .5,
               'selected_parameters': tuning,
               'sklearn_version': sklearn.__version__, 'python_version': platform.python_version(),
               'model_description': 'Random Forest engineered (retrained locally for demonstration)',
               'explanation': 'These metrics are computed from the actual held-out test partition.'}

    # Deterministically select authentic held-out cases, without any raw URLs/domains.
    # Include examples of correctly recognized phishing/legitimate plus errors if present.
    test = Xte.copy()
    test['actual_phishing'] = yte.to_numpy()
    test['predicted_phishing'] = labels
    test['phishing_probability'] = predicted
    test['source_row_index'] = Xte.index.to_numpy()
    categories = [
        ('Correct phishing', (test.actual_phishing == 1) & (test.predicted_phishing == 1), 3),
        ('Correct legitimate', (test.actual_phishing == 0) & (test.predicted_phishing == 0), 3),
        ('Missed phishing', (test.actual_phishing == 1) & (test.predicted_phishing == 0), 2),
        ('False alarm', (test.actual_phishing == 0) & (test.predicted_phishing == 1), 2),
    ]
    pieces = []
    for name, mask, number in categories:
        filtered = test.loc[mask]
        if len(filtered):
            part = filtered.sample(n=min(number, len(filtered)), random_state=SEED).copy()
            part.insert(0, 'case_type', name)
            pieces.append(part)
    examples = pd.concat(pieces, ignore_index=True)
    examples.insert(0, 'example_id', ['Example %02d' % (i+1) for i in range(len(examples))])
    examples.to_csv(out/'heldout_examples_numeric_only.csv', index=False)
    joblib.dump({'model': model, 'features': list(X.columns), 'metadata': results}, out/'phishing_random_forest_demo.joblib')
    (out/'demo_metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print('Prepared real model + held-out examples in:', out.resolve())
    print('Test confusion matrix: TN=%d FP=%d FN=%d TP=%d' % (tn, fp, fn, tp))
    print('Sample rows:', len(examples))
    print('No raw URLs, domain names, or page titles exported.')

if __name__ == '__main__':
    main()
