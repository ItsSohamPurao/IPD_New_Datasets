"""
01_baseline.py

BASELINE MODEL (ALL FEATURES) — No feature selection applied.
Evaluates on all 3 datasets with identical SVM hyperparameters.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import time
from base_module_new import (
    DATASETS, load_and_preprocess, train_and_evaluate,
    save_results, SVM_PARAMS
)

ALGORITHM_NAME = "Baseline"

for dataset_name in DATASETS:
    print("\n" + "=" * 70)
    print(f"  {ALGORITHM_NAME} on {dataset_name}")
    print("=" * 70)

    # 1. Load & preprocess
    (X_train, X_test, y_train, y_test,
     feature_names, class_names, dataset_info) = load_and_preprocess(dataset_name)

    n_features = len(feature_names)
    print(f"\n  Baseline uses ALL {n_features} features")

    # 2. No feature selection — use all features
    start_time = time.time()
    X_train_selected = X_train
    X_test_selected = X_test
    selected_features = feature_names.copy()
    elapsed = time.time() - start_time

    # 3. Train & evaluate
    clf, y_pred, report = train_and_evaluate(
        X_train_selected, X_test_selected,
        y_train, y_test, class_names
    )

    # 4. Save results
    fs_params = {"method": "None (Baseline)", "description": "All features used"}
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
print("ALL BASELINE EVALUATIONS COMPLETE")
print("=" * 70)
