"""
12_rf_importances.py

FEATURE SELECTION: Random Forest Feature Importances
Selects features based on RF's Gini importance scores.

Parameters (same as original):
  - estimator: RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
  - SelectFromModel with max_features = int(0.7 * n_features)
    (original used 28, which was 70% of 40 diabetes features)
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import time
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier
from base_module_new import (
    DATASETS, load_and_preprocess, train_and_evaluate,
    save_results, SVM_PARAMS, RANDOM_STATE
)

ALGORITHM_NAME = "RandomForest_Importances"

for dataset_name in DATASETS:
    print("\n" + "=" * 70)
    print(f"  {ALGORITHM_NAME} on {dataset_name}")
    print("=" * 70)

    # 1. Load & preprocess
    (X_train, X_test, y_train, y_test,
     feature_names, class_names, dataset_info) = load_and_preprocess(dataset_name)

    n_features = len(feature_names)
    max_features = int(0.7 * n_features)

    print(f"\n  --- Applying RF Feature Importances ---")
    start_time = time.time()

    # Same estimator as original
    estimator = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    print("  Fitting RandomForest model...")
    estimator.fit(X_train, y_train)

    # SelectFromModel with proportional max_features
    selector = SelectFromModel(estimator, prefit=True, max_features=max_features)

    # Transform data
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)

    # Get selected features
    selected_mask = selector.get_support()
    selected_features = [feature_names[i] for i in range(n_features) if selected_mask[i]]

    elapsed = time.time() - start_time

    print(f"  ✓ RF fitting complete in {elapsed/60:.2f} minutes")
    print(f"  Selected: {len(selected_features)}/{n_features} features (max_features={max_features})")

    # 2. Train & evaluate
    clf, y_pred, report = train_and_evaluate(
        X_train_selected, X_test_selected,
        y_train, y_test, class_names
    )

    # 3. Save results
    fs_params = {
        "method": "SelectFromModel with RandomForestClassifier",
        "estimator": "RandomForestClassifier(n_estimators=100)",
        "max_features": max_features,
        "max_features_ratio": 0.7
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
print("ALL RandomForest_Importances EVALUATIONS COMPLETE")
print("=" * 70)
