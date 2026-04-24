import joblib
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# load test data from cache
test_cache = "data_cache/test_data.npz"
test_data  = np.load(test_cache)

X_test = test_data["X_test"]
y_test = test_data["y_test"]

print("Test data loaded:", X_test.shape)

# cap at 300k rows to keep evaluation fast
if len(X_test) > 300000:
    idx    = np.random.choice(len(X_test), 300000, replace=False)
    X_test = X_test[idx]
    y_test = y_test[idx]
    print("Reduced test size:", X_test.shape)

# load models
rf_model  = joblib.load("models_saved/random_forest.pkl")
xgb_model = joblib.load("models_saved/xgboost.pkl")
mlp_model = joblib.load("models_saved/mlp.pkl")
iso_model = joblib.load("models_saved/isolation.pkl")

results = {}

# random forest — threshold 0.02
print("\nEvaluating Random Forest (threshold=0.02)...")

rf_probs = rf_model.predict_proba(X_test)[:, 1]
rf_pred  = (rf_probs >= 0.02).astype(int)

rf_acc  = accuracy_score(y_test, rf_pred)
rf_prec = precision_score(y_test, rf_pred, zero_division=0)
rf_rec  = recall_score(y_test, rf_pred, zero_division=0)
rf_f1   = f1_score(y_test, rf_pred, zero_division=0)
rf_cm   = confusion_matrix(y_test, rf_pred)

results["Random Forest"] = {
    "Accuracy":         rf_acc,
    "Precision":        rf_prec,
    "Recall":           rf_rec,
    "F1 Score":         rf_f1,
    "Confusion Matrix": rf_cm,
}

print("Accuracy:",  round(rf_acc,  4))
print("Precision:", round(rf_prec, 4))
print("Recall:",    round(rf_rec,  4))
print("F1 Score:",  round(rf_f1,   4))
print("Confusion Matrix:\n", rf_cm)

# xgboost — threshold 0.002
print("\nEvaluating XGBoost (threshold=0.002)...")

xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
xgb_pred  = (xgb_probs >= 0.002).astype(int)

xgb_acc  = accuracy_score(y_test, xgb_pred)
xgb_prec = precision_score(y_test, xgb_pred, zero_division=0)
xgb_rec  = recall_score(y_test, xgb_pred, zero_division=0)
xgb_f1   = f1_score(y_test, xgb_pred, zero_division=0)
xgb_cm   = confusion_matrix(y_test, xgb_pred)

results["XGBoost"] = {
    "Accuracy":         xgb_acc,
    "Precision":        xgb_prec,
    "Recall":           xgb_rec,
    "F1 Score":         xgb_f1,
    "Confusion Matrix": xgb_cm,
}

print("Accuracy:",  round(xgb_acc,  4))
print("Precision:", round(xgb_prec, 4))
print("Recall:",    round(xgb_rec,  4))
print("F1 Score:",  round(xgb_f1,   4))
print("Confusion Matrix:\n", xgb_cm)

# mlp default threshold 0.5
print("\nEvaluating MLP...")

mlp_pred = mlp_model.predict(X_test)

mlp_acc  = accuracy_score(y_test, mlp_pred)
mlp_prec = precision_score(y_test, mlp_pred, zero_division=0)
mlp_rec  = recall_score(y_test, mlp_pred, zero_division=0)
mlp_f1   = f1_score(y_test, mlp_pred, zero_division=0)
mlp_cm   = confusion_matrix(y_test, mlp_pred)

results["MLP"] = {
    "Accuracy":         mlp_acc,
    "Precision":        mlp_prec,
    "Recall":           mlp_rec,
    "F1 Score":         mlp_f1,
    "Confusion Matrix": mlp_cm,
}

print("Accuracy:",  round(mlp_acc,  4))
print("Precision:", round(mlp_prec, 4))
print("Recall:",    round(mlp_rec,  4))
print("F1 Score:",  round(mlp_f1,   4))
print("Confusion Matrix:\n", mlp_cm)

# isolation forest
print("\nEvaluating Isolation Forest...")

iso_pred_raw = iso_model.predict(X_test)
iso_pred     = np.where(iso_pred_raw == -1, 1, 0)

iso_acc  = accuracy_score(y_test, iso_pred)
iso_prec = precision_score(y_test, iso_pred, zero_division=0)
iso_rec  = recall_score(y_test, iso_pred, zero_division=0)
iso_f1   = f1_score(y_test, iso_pred, zero_division=0)
iso_cm   = confusion_matrix(y_test, iso_pred)

results["Isolation Forest"] = {
    "Accuracy":         iso_acc,
    "Precision":        iso_prec,
    "Recall":           iso_rec,
    "F1 Score":         iso_f1,
    "Confusion Matrix": iso_cm,
}

print("Accuracy:",  round(iso_acc,  4))
print("Precision:", round(iso_prec, 4))
print("Recall:",    round(iso_rec,  4))
print("F1 Score:",  round(iso_f1,   4))
print("Confusion Matrix:\n", iso_cm)

# final summary
print("\n" + "="*30)
print("FINAL MODEL COMPARISON")
print("="*30)

for name, metrics in results.items():
    print(f"\n{name}")
    print("Accuracy:",  round(metrics["Accuracy"],  4))
    print("Precision:", round(metrics["Precision"], 4))
    print("Recall:",    round(metrics["Recall"],    4))
    print("F1 Score:",  round(metrics["F1 Score"],  4))