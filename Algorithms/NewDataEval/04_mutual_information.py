"""
04_mutual_information.py

FEATURE SELECTION: Mutual Information (Classification)
Selects top 70% of features by mutual information score.

Parameters (same as original):
  - k = int(0.7 * n_features)
  - score_func = mutual_info_classif
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import time
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from base_module_new import (
    DATASETS, load_and_preprocess, train_and_evaluate,
    save_results, SVM_PARAMS
)

ALGORITHM_NAME = "Mutual_Information"

for dataset_name in DATASETS:
    print("\n" + "=" * 70)
    print(f"  {ALGORITHM_NAME} on {dataset_name}")
    print("=" * 70)

    # 1. Load & preprocess
    (X_train, X_test, y_train, y_test,
     feature_names, class_names, dataset_info) = load_and_preprocess(dataset_name)

    n_features = len(feature_names)
    k = int(0.7 * n_features)

    print(f"\n  --- Applying Mutual Information ---")
    print(f"  Selecting top {k} features out of {n_features}...")
    start_time = time.time()

    selector = SelectKBest(
        score_func=mutual_info_classif,
        k=k
    )

    selector.fit(X_train, y_train)
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)

    # Get selected feature names
    selected_indices = selector.get_support(indices=True)
    selected_features = [feature_names[i] for i in selected_indices]

    elapsed = time.time() - start_time

    print(f"  Selected: {len(selected_features)} features")
    print(f"  Discarded: {n_features - len(selected_features)} features")

    # 2. Train & evaluate
    clf, y_pred, report = train_and_evaluate(
        X_train_selected, X_test_selected,
        y_train, y_test, class_names
    )

    # 3. Save results
    fs_params = {
        "method": "SelectKBest with mutual_info_classif",
        "k": k,
        "k_ratio": 0.7
    }
    save_results(
        algorithm_name=ALGORITHM_NAME,
        dataset_name=dataset_name,
        selected_features=selected_features,
        all_features=feature_names,
        report=report,
        class_names=class_names,
        fs_params=fs_params,
        execution_time=elapsed,
        dataset_info=dataset_info
    )

    print(f"\n  ✓ {ALGORITHM_NAME} on {dataset_name} COMPLETE")

print("\n" + "=" * 70)
print("ALL Mutual Information EVALUATIONS COMPLETE")
print("=" * 70)
