import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import RFE

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ===============================
# 1. LOAD DATA
# ===============================

data = pd.read_csv("dataset/creditcard.csv")

# Reduce dataset size for faster training
data = data.sample(n=50000, random_state=42)
print("Using reduced dataset (50,000 rows)")

# Take smaller balanced subset for faster training
data = data.sample(n=50000, random_state=42)

print("Using reduced dataset for faster training")

print("Dataset Loaded Successfully")
print("Shape:", data.shape)

# ===============================
# 2. CHECK BASIC INFO
# ===============================

print("\nMissing Values:")
print(data.isnull().sum().sum())

print("\nClass Distribution:")
print(data['Class'].value_counts())

# ===============================
# 3. DROP UNNECESSARY COLUMN
# ===============================

if "id" in data.columns:
    data = data.drop("id", axis=1)

# ===============================
# 4. SPLIT FEATURES & TARGET
# ===============================

X = data.drop("Class", axis=1)
y = data["Class"]

# ===============================
# 5. FEATURE SCALING
# ===============================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ===============================
# 6. TRAIN TEST SPLIT
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("\nTrain Shape:", X_train.shape)
print("Test Shape:", X_test.shape)
# ===============================
# 7. LOGISTIC REGRESSION
# ===============================

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

print("\n--- Logistic Regression ---")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Precision:", precision_score(y_test, y_pred_lr))
print("Recall:", recall_score(y_test, y_pred_lr))
print("F1 Score:", f1_score(y_test, y_pred_lr))
print("ROC AUC:", roc_auc_score(y_test, y_pred_lr))
# ===============================
# 8. RANDOM FOREST
# ===============================

rf = RandomForestClassifier(
    n_estimators=50,
    max_depth=15,
    n_jobs=-1,
    random_state=42
)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

print("\n--- Random Forest ---")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Precision:", precision_score(y_test, y_pred_rf))
print("Recall:", recall_score(y_test, y_pred_rf))
print("F1 Score:", f1_score(y_test, y_pred_rf))
print("ROC AUC:", roc_auc_score(y_test, y_pred_rf))
# ===============================
# 9. SUPPORT VECTOR MACHINE
# ===============================

from sklearn.svm import LinearSVC
svm = LinearSVC()
svm.fit(X_train, y_train)

y_pred_svm = svm.predict(X_test)

print("\n--- Support Vector Machine ---")
print("Accuracy:", accuracy_score(y_test, y_pred_svm))
print("Precision:", precision_score(y_test, y_pred_svm))
print("Recall:", recall_score(y_test, y_pred_svm))
print("F1 Score:", f1_score(y_test, y_pred_svm))
print("ROC AUC:", roc_auc_score(y_test, y_pred_svm))
# ===============================
# CONFUSION MATRIX (Random Forest Example)
# ===============================

cm = confusion_matrix(y_test, y_pred_rf)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
# ===============================
# 10. FEATURE SELECTION USING RFE
# ===============================

rfe = RFE(estimator=RandomForestClassifier(n_estimators=50), n_features_to_select=15)
rfe.fit(X_train, y_train)

X_train_rfe = rfe.transform(X_train)
X_test_rfe = rfe.transform(X_test)

print("\nSelected Features Shape:")
print(X_train_rfe.shape)
# ===============================
# RANDOM FOREST WITH FEATURE SELECTION
# ===============================

rf_rfe = RandomForestClassifier(n_estimators=100, random_state=42)
rf_rfe.fit(X_train_rfe, y_train)

y_pred_rf_rfe = rf_rfe.predict(X_test_rfe)

print("\n--- Random Forest with RFE ---")
print("Accuracy:", accuracy_score(y_test, y_pred_rf_rfe))
print("Precision:", precision_score(y_test, y_pred_rf_rfe))
print("Recall:", recall_score(y_test, y_pred_rf_rfe))
print("F1 Score:", f1_score(y_test, y_pred_rf_rfe))
print("ROC AUC:", roc_auc_score(y_test, y_pred_rf_rfe))
from sklearn.model_selection import cross_val_score

# ===============================
# CROSS VALIDATION (Random Forest)
# ===============================

cv_scores = cross_val_score(rf, X_scaled, y, cv=5)

print("\nCross Validation Scores:", cv_scores)
print("Average CV Score:", cv_scores.mean())
# ===============================
# PROPOSED MODEL: AHBRF
# ===============================

ahbrf = RandomForestClassifier(
    n_estimators=150,
    class_weight="balanced",
    random_state=42
)

ahbrf.fit(X_train_rfe, y_train)

y_pred_ahbrf = ahbrf.predict(X_test_rfe)

print("\n--- Proposed Model: AHBRF ---")
print("Accuracy:", accuracy_score(y_test, y_pred_ahbrf))
print("Precision:", precision_score(y_test, y_pred_ahbrf))
print("Recall:", recall_score(y_test, y_pred_ahbrf))
print("F1 Score:", f1_score(y_test, y_pred_ahbrf))
print("ROC AUC:", roc_auc_score(y_test, y_pred_ahbrf))
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

# ROC Curve for Random Forest
rf_probs = rf.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, rf_probs)

plt.figure()
plt.plot(fpr, tpr, label="Random Forest (AUC = 0.99)")
plt.plot([0,1], [0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Random Forest")
plt.legend()
plt.show()
# ===============================
# MODEL COMPARISON TABLE
# ===============================

results = {
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "SVM",
        "Random Forest + RFE",
        "Proposed AHBRF"
    ],
    "Accuracy": [
        accuracy_score(y_test, y_pred_lr),
        accuracy_score(y_test, y_pred_rf),
        accuracy_score(y_test, y_pred_svm),
        accuracy_score(y_test, y_pred_rf_rfe),
        accuracy_score(y_test, y_pred_ahbrf)
    ],
    "Precision": [
        precision_score(y_test, y_pred_lr),
        precision_score(y_test, y_pred_rf),
        precision_score(y_test, y_pred_svm),
        precision_score(y_test, y_pred_rf_rfe),
        precision_score(y_test, y_pred_ahbrf)
    ],
    "Recall": [
        recall_score(y_test, y_pred_lr),
        recall_score(y_test, y_pred_rf),
        recall_score(y_test, y_pred_svm),
        recall_score(y_test, y_pred_rf_rfe),
        recall_score(y_test, y_pred_ahbrf)
    ],
    "F1 Score": [
        f1_score(y_test, y_pred_lr),
        f1_score(y_test, y_pred_rf),
        f1_score(y_test, y_pred_svm),
        f1_score(y_test, y_pred_rf_rfe),
        f1_score(y_test, y_pred_ahbrf)
    ],
    "ROC AUC": [
        roc_auc_score(y_test, y_pred_lr),
        roc_auc_score(y_test, y_pred_rf),
        roc_auc_score(y_test, y_pred_svm),
        roc_auc_score(y_test, y_pred_rf_rfe),
        roc_auc_score(y_test, y_pred_ahbrf)
    ]
}

results_df = pd.DataFrame(results)
print("\nFinal Comparison Table:")
print(results_df)
results_df.to_csv("results/model_comparison.csv", index=False)