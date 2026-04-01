"""
13_permutation_importance.py

FEATURE SELECTION: Permutation Importance with Random Forest
Measures importance by shuffling feature values and measuring accuracy drop.
Selects top 70% of features.

Parameters (same as original):
  - estimator: RandomForestClassifier(n_estimators=100)
  - n_repeats = 10
  - scoring: 'f1' (binary) or 'f1_macro' (multi-class)
  - Select top 70%
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import time
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier
from base_module_new import (
    DATASETS, load_and_preprocess, train_and_evaluate,
    save_results, get_scoring, SVM_PARAMS, RANDOM_STATE
)

ALGORITHM_NAME = "Permutation_Importance_RF"

for dataset_name in DATASETS:
    print("\n" + "=" * 70)
    print(f"  {ALGORITHM_NAME} on {dataset_name}")
    print("=" * 70)

    (X_train, X_test, y_train, y_test,
     feature_names, class_names, dataset_info) = load_and_preprocess(dataset_name)

    n_features = len(feature_names)
    n_select = int(0.7 * n_features)
    scoring = get_scoring(y_train)

    print(f"\n  --- Applying Permutation Importance ---")
    start_time = time.time()

    estimator = RandomForestClassifier(
        n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
    )

    print("  Fitting RandomForest model...")
    estimator.fit(X_train, y_train)

    print(f"  Calculating permutation importances (scoring={scoring})...")
    perm_imp = permutation_importance(
        estimator, X_test, y_test,
        n_repeats=10, random_state=RANDOM_STATE,
        scoring=scoring, n_jobs=-1
    )

    importances = perm_imp.importances_mean
    imp_df = pd.DataFrame({
        'feature': feature_names, 'importance': importances
    }).sort_values(by='importance', ascending=False)

    selected_features = imp_df['feature'].head(n_select).tolist()

    idx_map = {feat: i for i, feat in enumerate(feature_names)}
    final_idx = [idx_map[f] for f in selected_features]

    X_train_selected = X_train[:, final_idx]
    X_test_selected = X_test[:, final_idx]

    elapsed = time.time() - start_time
    print(f"  Selected: {len(selected_features)}/{n_features}")

    clf, y_pred, report = train_and_evaluate(
        X_train_selected, X_test_selected, y_train, y_test, class_names
    )

    fs_params = {
        "method": "Permutation Importance with RandomForest",
        "estimator": "RandomForestClassifier(n_estimators=100)",
        "n_repeats": 10, "scoring": scoring,
        "n_select": n_select, "n_select_ratio": 0.7
    }
    save_results(ALGORITHM_NAME, dataset_name, selected_features,
                 feature_names, report, class_names, fs_params,
                 elapsed, dataset_info)

    print(f"\n  ✓ {ALGORITHM_NAME} on {dataset_name} COMPLETE")

print("\n" + "=" * 70)
print("ALL Permutation_Importance EVALUATIONS COMPLETE")
print("=" * 70)
