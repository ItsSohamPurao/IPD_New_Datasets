"""
11_l1_lasso.py

FEATURE SELECTION: L1/Lasso Regularization with LinearSVC
Uses L1 penalty to push unimportant feature coefficients to zero.

Parameters (same as original):
  - estimator: LinearSVC(penalty='l1', C=0.05, dual=False, max_iter=5000)
  - threshold: 1e-5 (features with |coef| > threshold are selected)
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import time
from sklearn.feature_selection import SelectFromModel
from sklearn.svm import LinearSVC
from base_module_new import (
    DATASETS, load_and_preprocess, train_and_evaluate,
    save_results, SVM_PARAMS, RANDOM_STATE
)

ALGORITHM_NAME = "L1_Lasso_SVM"

for dataset_name in DATASETS:
    print("\n" + "=" * 70)
    print(f"  {ALGORITHM_NAME} on {dataset_name}")
    print("=" * 70)

    # 1. Load & preprocess
    (X_train, X_test, y_train, y_test,
     feature_names, class_names, dataset_info) = load_and_preprocess(dataset_name)

    n_features = len(feature_names)

    print(f"\n  --- Applying L1/Lasso SVM ---")
    start_time = time.time()

    # Same estimator as original
    estimator = LinearSVC(
        penalty='l1',
        C=0.05,
        dual=False,
        random_state=RANDOM_STATE,
        max_iter=5000
    )

    print("  Fitting L1 model to find feature importances...")
    estimator.fit(X_train, y_train)

    # SelectFromModel with same threshold
    selector = SelectFromModel(estimator, prefit=True, threshold=1e-5)

    # Transform data
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)

    # Get selected features
    selected_mask = selector.get_support()
    selected_features = [feature_names[i] for i in range(n_features) if selected_mask[i]]

    elapsed = time.time() - start_time

    print(f"  ✓ L1 model fitting complete in {elapsed/60:.2f} minutes")
    print(f"  Selected: {len(selected_features)}/{n_features} features")

    # 2. Train & evaluate
    clf, y_pred, report = train_and_evaluate(
        X_train_selected, X_test_selected,
        y_train, y_test, class_names
    )

    # 3. Save results
    fs_params = {
        "method": "SelectFromModel with L1-penalized LinearSVC",
        "estimator": "LinearSVC(penalty='l1', C=0.05, dual=False, max_iter=5000)",
        "threshold": 1e-5,
        "C": 0.05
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
print("ALL L1_Lasso_SVM EVALUATIONS COMPLETE")
print("=" * 70)
