"""
05_rfe_svm.py

FEATURE SELECTION: Recursive Feature Elimination (RFE) with LinearSVC
Recursively removes features based on model coefficients.

Parameters (same as original):
  - estimator: LinearSVC(max_iter=5000, dual=False, random_state=42)
  - n_features_to_select = int(0.7 * n_features)
  - step = 1
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import time
from sklearn.feature_selection import RFE
from sklearn.svm import LinearSVC
from base_module_new import (
    DATASETS, load_and_preprocess, train_and_evaluate,
    save_results, SVM_PARAMS, RANDOM_STATE
)

ALGORITHM_NAME = "RFE_SVM"

for dataset_name in DATASETS:
    print("\n" + "=" * 70)
    print(f"  {ALGORITHM_NAME} on {dataset_name}")
    print("=" * 70)

    # 1. Load & preprocess
    (X_train, X_test, y_train, y_test,
     feature_names, class_names, dataset_info) = load_and_preprocess(dataset_name)

    n_features = len(feature_names)
    n_features_to_select = int(0.7 * n_features)

    print(f"\n  --- Applying RFE ---")
    print(f"  Target: Select {n_features_to_select} out of {n_features} features")
    start_time = time.time()

    # Same estimator as original
    estimator = LinearSVC(
        random_state=RANDOM_STATE,
        max_iter=5000,
        dual=False
    )

    selector = RFE(
        estimator=estimator,
        n_features_to_select=n_features_to_select,
        step=1,
        verbose=1
    )

    print(f"  Running RFE (will train ~{n_features - n_features_to_select} models)...")
    selector.fit(X_train, y_train)

    # Transform data
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)

    # Get selected features
    selected_mask = selector.get_support()
    selected_features = [feature_names[i] for i in range(n_features) if selected_mask[i]]

    elapsed = time.time() - start_time

    print(f"\n  ✓ RFE completed in {elapsed/60:.2f} minutes")
    print(f"  Selected: {len(selected_features)} features")

    # 2. Train & evaluate
    clf, y_pred, report = train_and_evaluate(
        X_train_selected, X_test_selected,
        y_train, y_test, class_names
    )

    # 3. Save results
    fs_params = {
        "method": "RFE with LinearSVC",
        "estimator": "LinearSVC(max_iter=5000, dual=False)",
        "n_features_to_select": n_features_to_select,
        "n_features_ratio": 0.7,
        "step": 1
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
print("ALL RFE_SVM EVALUATIONS COMPLETE")
print("=" * 70)
