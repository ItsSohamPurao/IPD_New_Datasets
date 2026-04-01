import numpy as np
import pandas as pd
from sklearn.feature_selection import RFECV, mutual_info_regression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
import json
warnings.filterwarnings("ignore")

DATA_PATH = r"D:\ACTUAL_STUDY_MATERIAL\PythonCodes\IPD\Data\players_fifa22.csv"

df = pd.read_csv(DATA_PATH)
df.drop_duplicates(inplace=True)
df.drop(['NationalPosition', 'NationalNumber'], axis=1, inplace=True, errors='ignore')

cols_to_fill = ['ClubPosition', 'ClubNumber', 'ContractUntil']
for col in cols_to_fill:
    if col in df.columns:
        df[col].fillna(df[col].mode()[0], inplace=True)

le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col].astype(str))

X = df.drop('Overall', axis=1)
y = df['Overall']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_train_df = pd.DataFrame(X_train_scaled, columns=X.columns)

all_features = X.columns.tolist()

feature_votes = {feat: 0 for feat in all_features}
MIG_PERCENTILE = 25
EXTRATREES_PERCENTILE = 25
FINAL_THRESHOLD = 2

print("Running MI...")
mi_scores = mutual_info_regression(X_train_df, y_train, random_state=42)
mi_threshold = np.percentile(mi_scores, MIG_PERCENTILE)
for i, feat in enumerate(all_features):
    if mi_scores[i] >= mi_threshold:
        feature_votes[feat] += 1

print("Running RFECV...")
estimator = DecisionTreeRegressor(random_state=42)
rfecv = RFECV(estimator=estimator, step=1, cv=3, scoring='r2', n_jobs=-1)
rfecv.fit(X_train_df, y_train)
for i, feat in enumerate(all_features):
    if rfecv.support_[i]:
        feature_votes[feat] += 1

print("Running ExtraTrees...")
et = ExtraTreesRegressor(n_estimators=50, random_state=42, n_jobs=-1)
et.fit(X_train_df, y_train)
et_scores = et.feature_importances_
et_threshold = np.percentile(et_scores, EXTRATREES_PERCENTILE)
for i, feat in enumerate(all_features):
    if et_scores[i] >= et_threshold:
        feature_votes[feat] += 1

final_features_msfs = [feat for feat, count in feature_votes.items() if count >= FINAL_THRESHOLD]
print("Selected:", final_features_msfs)

with open("fifa_msfs_features.json", "w") as f:
    json.dump(final_features_msfs, f)
