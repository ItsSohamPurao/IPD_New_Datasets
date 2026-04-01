"""
10_rfecv_svm.py

FEATURE SELECTION: RFECV with LinearSVC
Recursive Feature Elimination with Cross-Validation — automatically finds optimal feature count.

Parameters (same as original):
  - estimator: LinearSVC(max_iter=5000, dual=False, random_state=42)
  - cv: StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  - scoring: 'f1' (binary) or 'f1_macro' (multi-class)
  - step = 1
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import time
from sklearn.feature_selection import RFECV
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
from base_module_new import (
    DATASETS, load_and_preprocess, train_and_evaluate,
    save_results, get_scoring, SVM_PARAMS, RANDOM_STATE
)

ALGORITHM_NAME = "RFECV_SVM"

for dataset_name in DATASETS:
    print("\n" + "=" * 70)
    print(f"  {ALGORITHM_NAME} on {dataset_name}")
    print("=" * 70)

    # 1. Load & preprocess
    (X_train, X_test, y_train, y_test,
     feature_names, class_names, dataset_info) = load_and_preprocess(dataset_name)

    n_features = len(feature_names)
    scoring = get_scoring(y_train)

    print(f"\n  --- Applying RFECV ---")
    print(f"  Scoring: {scoring}")
    start_time = time.time()

    # Same estimator as original
    estimator = LinearSVC(
        random_state=RANDOM_STATE,
        max_iter=5000,
        dual=False
    )

    cv_splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    selector = RFECV(
        estimator=estimator,
        step=1,
        cv=cv_splitter,
        scoring=scoring,
        n_jobs=-1,
        verbose=1
    )

    print("  Running RFECV... (this may take a while)")
    selector.fit(X_train, y_train)

    # Transform data
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)

    # Get selected features
    selected_mask = selector.get_support()
    selected_features = [feature_names[i] for i in range(n_features) if selected_mask[i]]

    elapsed = time.time() - start_time

    print(f"\n  ✓ RFECV completed in {elapsed/60:.2f} minutes")
    print(f"  Optimal features: {selector.n_features_}")
    print(f"  Selected: {len(selected_features)}/{n_features} features")

    # 2. Train & evaluate
    clf, y_pred, report = train_and_evaluate(
        X_train_selected, X_test_selected,
        y_train, y_test, class_names
    )

    # 3. Save results
    fs_params = {
        "method": "RFECV with LinearSVC",
        "estimator": "LinearSVC(max_iter=5000, dual=False)",
        "cv": "StratifiedKFold(n_splits=5)",
        "scoring": scoring,
        "step": 1,
        "optimal_n_features": int(selector.n_features_)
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
print("ALL RFECV_SVM EVALUATIONS COMPLETE")
print("=" * 70)
