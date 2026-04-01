"""
09_msfs.py

FEATURE SELECTION: MSFS (Multi-Strategy Feature Selection)
Ensemble voting across 3 methods × 3 iterations:
  1. Mutual Information Gain (MIG) — top 75%
  2. RFECV with RandomForest
  3. ExtraTrees importances — top 75%

A feature must appear in ≥2 of 3 methods per iteration,
then in a majority of iterations to be selected.

Parameters (same as original):
  - n_iterations = 3
  - MIG percentile threshold = 25 (top 75%)
  - RFECV: RF, step=1, StratifiedKFold(3), scoring='f1' (or 'f1_macro')
  - ExtraTrees percentile threshold = 25 (top 75%)

WARNING: MSFS is VERY SLOW (30-60+ minutes per dataset).
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import time
from sklearn.feature_selection import mutual_info_classif, RFECV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from collections import defaultdict
from base_module_new import (
    DATASETS, load_and_preprocess, train_and_evaluate,
    save_results, get_scoring, SVM_PARAMS, RANDOM_STATE
)

ALGORITHM_NAME = "MSFS_Selector"

for dataset_name in DATASETS:
    print("\n" + "=" * 70)
    print(f"  {ALGORITHM_NAME} on {dataset_name}")
    print("=" * 70)

    # 1. Load & preprocess
    (X_train, X_test, y_train, y_test,
     feature_names, class_names, dataset_info) = load_and_preprocess(dataset_name)

    n_features = len(feature_names)
    scoring = get_scoring(y_train)

    print(f"\n  --- Applying MSFS (Ensemble Voting) ---")
    print(f"  WARNING: This is very slow and may take 30+ minutes.")
    start_time = time.time()

    # Convert to DataFrames for feature name tracking
    X_train_df = pd.DataFrame(X_train, columns=feature_names)
    X_test_df = pd.DataFrame(X_test, columns=feature_names)

    feature_votes = defaultdict(int)
    n_iterations = 3

    cv_splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    for i in range(n_iterations):
        print(f"\n  -> Iteration {i+1}/{n_iterations}...")

        # --- 1. Mutual Information Gain (MIG) ---
        print(f"     Running MIG...")
        mig = mutual_info_classif(X_train_df, y_train, random_state=RANDOM_STATE + i)
        mig_threshold = np.percentile(mig, 25)
        mig_selected = X_train_df.columns[mig >= mig_threshold]
        print(f"     ...MIG selected {len(mig_selected)} features")

        # --- 2. RFECV with RandomForest ---
        print(f"     Running RFECV (slowest part)...")
        rf = RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE + i)
        rfecv = RFECV(estimator=rf, step=1, cv=cv_splitter, scoring=scoring, n_jobs=-1)
        rfecv.fit(X_train_df, y_train)
        rfecv_selected = X_train_df.columns[rfecv.support_]
        print(f"     ...RFECV selected {len(rfecv_selected)} features")

        # --- 3. Embedded Selection (ExtraTrees) ---
        print(f"     Running ExtraTrees...")
        etc = ExtraTreesClassifier(n_jobs=-1, random_state=RANDOM_STATE + i)
        etc.fit(X_train_df, y_train)
        etc_threshold = np.percentile(etc.feature_importances_, 25)
        etc_selected = X_train_df.columns[etc.feature_importances_ >= etc_threshold]
        print(f"     ...ExtraTrees selected {len(etc_selected)} features")

        # --- Tally votes (must appear in ≥2 of 3 methods) ---
        all_selected = set(mig_selected).union(rfecv_selected).union(etc_selected)
        for feature in all_selected:
            votes = 0
            if feature in mig_selected: votes += 1
            if feature in rfecv_selected: votes += 1
            if feature in etc_selected: votes += 1
            if votes >= 2:
                feature_votes[feature] += 1

    # Final selection: majority of iterations
    final_vote_threshold = n_iterations // 2 + 1
    selected_features = [
        feature for feature, count in feature_votes.items()
        if count >= final_vote_threshold
    ]

    elapsed = time.time() - start_time

    print(f"\n  ✓ MSFS completed in {elapsed/60:.2f} minutes")
    print(f"  Selected: {len(selected_features)}/{n_features} features")

    # Filter final datasets
    X_train_selected = X_train_df[selected_features].values
    X_test_selected = X_test_df[selected_features].values

    # 2. Train & evaluate
    clf, y_pred, report = train_and_evaluate(
        X_train_selected, X_test_selected,
        y_train, y_test, class_names
    )

    # 3. Save results
    fs_params = {
        "method": "MSFS (MIG + RFECV + ExtraTrees ensemble voting)",
        "n_iterations": n_iterations,
        "mig_percentile_threshold": 25,
        "rfecv_scoring": scoring,
        "rfecv_cv_folds": 3,
        "extratrees_percentile_threshold": 25,
        "final_vote_threshold": final_vote_threshold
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
print("ALL MSFS EVALUATIONS COMPLETE")
print("=" * 70)
