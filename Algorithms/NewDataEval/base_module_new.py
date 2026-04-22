"""
base_module_new.py

SHARED MODULE for evaluating feature selection algorithms on multiple preprocessed datasets.
Place this file in the same directory as the algorithm scripts.

Datasets:
  1. Malware.csv           - Binary classification (Result: 0/1), 87 cols
  2. cleaned_TUANDROMD.csv - Binary classification (Label: 0.0/1.0), 242 cols
  3. dropout.csv           - Multi-class classification (Target: Dropout/Graduate/Enrolled), 37 cols

All datasets are ALREADY preprocessed — no feature engineering or encoding needed.
Only StandardScaler is applied to features.
"""

import pandas as pd
import numpy as np
import json
import os
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import classification_report

# ========================================
# PATHS & CONSTANTS
# ========================================

DATA_DIR = r'D:\ACTUAL_STUDY_MATERIAL\IPD_NEW_DATA\Data'
RESULTS_DIR = r'D:\ACTUAL_STUDY_MATERIAL\IPD_NEW_DATA\Results'

DATASETS = {
    'Malware': {
        'file': 'Malware.csv',
        'target_col': 'Result'
    },
    'TUANDROMD': {
        'file': 'cleaned_TUANDROMD.csv',
        'target_col': 'Label'
    },
    'Dropout': {
        'file': 'dropout.csv',
        'target_col': 'Target'
    }
}

RANDOM_STATE = 42
TEST_SIZE = 0.2
SVM_PARAMS = {
    'kernel': 'linear',
    'C': 1,
    'max_iter': 10000,
    'random_state': RANDOM_STATE
}


# ========================================
# DATA LOADING & PREPROCESSING
# ========================================

def load_and_preprocess(dataset_name):
    """
    Loads a preprocessed dataset, splits into train/test, and scales features.

    Args:
        dataset_name: Key from DATASETS dict ('Malware', 'TUANDROMD', 'Dropout')

    Returns:
        X_train_scaled  (np.ndarray): Scaled training features
        X_test_scaled   (np.ndarray): Scaled test features
        y_train         (np.ndarray): Training labels (int-encoded)
        y_test          (np.ndarray): Test labels (int-encoded)
        feature_names   (list[str]):  Column names of features
        class_names     (list[str]):  Human-readable class labels
        dataset_info    (dict):       Metadata about the dataset
    """
    config = DATASETS[dataset_name]
    csv_path = os.path.join(DATA_DIR, config['file'])
    target_col = config['target_col']

    print(f"\nLoading {dataset_name} from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"  Shape: {df.shape}")

    # Separate features and target
    X = df.drop(columns=[target_col])
    y_raw = df[target_col]
    feature_names = X.columns.tolist()

    # Handle target encoding
    if y_raw.dtype == 'object' or y_raw.dtype == 'str' :
        le = LabelEncoder()
        y = le.fit_transform(y_raw)
        class_names = le.classes_.tolist()
        print(f"  Target '{target_col}' label-encoded: {dict(zip(class_names, range(len(class_names))))}")
    else:
        y = y_raw.values.astype(int)
        class_names = [str(c) for c in sorted(np.unique(y))]

    print(f"  Features: {len(feature_names)}")
    print(f"  Classes: {class_names} (n={len(class_names)})")
    class_dist = {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    print(f"  Class distribution: {class_dist}")

    # Split (stratified, same random state as original)
    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Scale (StandardScaler, same as original pipeline)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"  Train: {X_train_scaled.shape[0]} samples, Test: {X_test_scaled.shape[0]} samples")

    dataset_info = {
        'file': config['file'],
        'total_samples': len(df),
        'train_samples': int(X_train_scaled.shape[0]),
        'test_samples': int(X_test_scaled.shape[0]),
        'n_features': len(feature_names),
        'n_classes': len(class_names),
        'class_names': class_names,
        'class_distribution': class_dist
    }

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_names, class_names, dataset_info


# ========================================
# SCORING HELPER
# ========================================

def get_scoring(y):
    """
    Returns appropriate F1 scoring metric based on number of classes.
    - Binary: 'f1'
    - Multi-class: 'f1_macro'
    """
    n_classes = len(np.unique(y))
    return 'f1' if n_classes == 2 else 'f1_macro'


# ========================================
# TRAINING & EVALUATION
# ========================================

def train_and_evaluate(X_train, X_test, y_train, y_test, class_names):
    """
    Standard SVM training and evaluation with identical hyperparameters.

    Uses: SVC(kernel='linear', C=1, max_iter=10000, class_weight='balanced', random_state=42)
    """
    print("  Training SVM classifier...")
    clf = SVC(
        kernel=SVM_PARAMS['kernel'],
        C=SVM_PARAMS['C'],
        max_iter=SVM_PARAMS['max_iter'],
        random_state=SVM_PARAMS['random_state'],
        class_weight='balanced'
    )
    clf.fit(X_train, y_train)

    print("  Evaluating...")
    y_pred = clf.predict(X_test)
    report = classification_report(
        y_test, y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    return clf, y_pred, report


# ========================================
# RESULTS SAVING
# ========================================

def save_results(algorithm_name, dataset_name, selected_features, all_features,
                 report, class_names, fs_params, execution_time, dataset_info):
    """
    Saves detailed results as JSON and appends summary to CSV.

    JSON contains: algorithm info, dataset info, feature selection params,
                   SVM params, full feature lists, classification report, timing.

    CSV contains: one row per algorithm-dataset pair with summary metrics.
    """
    print(f"\n  --- Saving Results for {algorithm_name} on {dataset_name} ---")

    # Create output directory
    dataset_results_dir = os.path.join(RESULTS_DIR, dataset_name)
    os.makedirs(dataset_results_dir, exist_ok=True)

    # Compute discarded features
    selected_set = set(selected_features) if isinstance(selected_features, list) else set(list(selected_features))
    all_set = set(all_features) if isinstance(all_features, list) else set(list(all_features))
    discarded_features = sorted(list(all_set - selected_set))
    selected_features_sorted = sorted(list(selected_set))

    # ---- JSON ----
    json_data = {
        'algorithm_name': algorithm_name,
        'dataset_name': dataset_name,
        'dataset_info': dataset_info,
        'feature_selection_params': fs_params,
        'svm_params': {**SVM_PARAMS, 'class_weight': 'balanced'},
        'features': {
            'original_count': len(all_features),
            'selected_count': len(selected_features),
            'discarded_count': len(discarded_features),
            'original': sorted(list(all_set)),
            'selected': selected_features_sorted,
            'discarded': discarded_features
        },
        'model_scores': report,
        'execution_time_seconds': round(execution_time, 2)
    }

    json_filename = f"{algorithm_name.lower().replace(' ', '_')}_{dataset_name}_results.json"
    json_path = os.path.join(dataset_results_dir, json_filename)
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=4)

    # ---- CSV ----
    csv_data = {
        'algorithm': algorithm_name,
        'dataset': dataset_name,
        'features_selected': len(selected_features),
        'features_discarded': len(discarded_features),
        'total_features': len(all_features),
        'accuracy': round(report['accuracy'], 6),
        'macro_precision': round(report['macro avg']['precision'], 6),
        'macro_recall': round(report['macro avg']['recall'], 6),
        'macro_f1': round(report['macro avg']['f1-score'], 6),
        'weighted_precision': round(report['weighted avg']['precision'], 6),
        'weighted_recall': round(report['weighted avg']['recall'], 6),
        'weighted_f1': round(report['weighted avg']['f1-score'], 6),
        'execution_time_s': round(execution_time, 2)
    }

    csv_path = os.path.join(dataset_results_dir, 'study_results.csv')
    results_df = pd.DataFrame([csv_data])
    if os.path.exists(csv_path):
        results_df.to_csv(csv_path, mode='a', header=False, index=False)
    else:
        results_df.to_csv(csv_path, index=False)

    # Print summary
    print(f"  ✓ JSON saved: {json_path}")
    print(f"  ✓ CSV appended: {csv_path}")
    print(f"  Selected: {len(selected_features)}/{len(all_features)} features")
    print(f"  Accuracy: {report['accuracy']:.4f}")
    print(f"  Macro F1: {report['macro avg']['f1-score']:.4f}")
    print(f"  Weighted F1: {report['weighted avg']['f1-score']:.4f}")
