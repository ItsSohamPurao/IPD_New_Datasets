"""
03_boruta.py

FEATURE SELECTION: Boruta Algorithm
All-relevant feature selection using shadow features and Random Forest.

Parameters (same as original):
  - RF: n_estimators=100, max_depth=5, class_weight='balanced'
  - Boruta: n_estimators='auto', perc=25, alpha=0.001, two_step=True, max_iter=100

WARNING: Boruta can be VERY slow on large feature sets (e.g., TUANDROMD with 241 features).
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import time
from sklearn.ensemble import RandomForestClassifier
from boruta import BorutaPy
from base_module_new import (
    DATASETS, load_and_preprocess, train_and_evaluate,
    save_results, SVM_PARAMS, RANDOM_STATE
)

ALGORITHM_NAME = "Boruta"

for dataset_name in DATASETS:
    print("\n" + "=" * 70)
    print(f"  {ALGORITHM_NAME} on {dataset_name}")
    print("=" * 70)

    # 1. Load & preprocess
    (X_train, X_test, y_train, y_test,
     feature_names, class_names, dataset_info) = load_and_preprocess(dataset_name)

    n_features = len(feature_names)

    print(f"\n  --- Applying Boruta Algorithm ---")
    start_time = time.time()

    # Define Random Forest as the base estimator (same params as original)
    rf_estimator = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight='balanced'
    )

    # Initialize Boruta (same params as original)
    feat_selector = BorutaPy(
        estimator=rf_estimator,
        n_estimators='auto',
        perc=25,
        alpha=0.001,
        two_step=True,
        max_iter=100,
        random_state=RANDOM_STATE,
        verbose=2
    )

    print("  Running Boruta (this may take several minutes)...")
    feat_selector.fit(X_train, y_train)

    # Get confirmed + tentative features
    confirmed_mask = feat_selector.support_
    tentative_mask = feat_selector.support_weak_
    selected_mask = confirmed_mask | tentative_mask

    confirmed_features = [feature_names[i] for i in range(n_features) if confirmed_mask[i]]
    tentative_features = [feature_names[i] for i in range(n_features) if tentative_mask[i]]
    selected_features = [feature_names[i] for i in range(n_features) if selected_mask[i]]

    # Transform data
    X_train_selected = X_train[:, selected_mask]
    X_test_selected = X_test[:, selected_mask]

    elapsed = time.time() - start_time

    print(f"\n  Confirmed: {len(confirmed_features)}, Tentative: {len(tentative_features)}")
    print(f"  Total selected: {len(selected_features)}/{n_features}")

    # 2. Train & evaluate
    clf, y_pred, report = train_and_evaluate(
        X_train_selected, X_test_selected,
        y_train, y_test, class_names
    )

    # 3. Save results
    fs_params = {
        "method": "BorutaPy",
        "base_estimator": "RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced')",
        "perc": 25,
        "alpha": 0.001,
        "two_step": True,
        "max_iter": 100,
        "confirmed_count": len(confirmed_features),
        "tentative_count": len(tentative_features)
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
print("ALL Boruta EVALUATIONS COMPLETE")
print("=" * 70)
