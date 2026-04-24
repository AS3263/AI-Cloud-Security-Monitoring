import requests
import os
import sys
import joblib
import numpy as np

API_URL = "http://127.0.0.1:8000"
results = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    results.append((name, status, detail))
    print(f"  [{status}]  {name}" + (f"  -> {detail}" if detail else ""))
    return condition


# 1. API health and connectivity

print("\n[1] API Health and Connectivity")

try:
    r = requests.get(f"{API_URL}/health", timeout=5)
    check("Health endpoint returns 200",       r.status_code == 200)
    check("Response contains 'status'",        "status"            in r.json())
    check("Response contains 'models_available'", "models_available" in r.json())
except Exception as e:
    check("Health endpoint reachable",            False, str(e))
    check("Response contains 'status'",           False, "API not reachable")
    check("Response contains 'models_available'", False, "API not reachable")


# 2. Prediction endpoint

print("\n[2] Prediction Endpoint")

dummy_features = [0.0] * 78

try:
    r    = requests.post(
        f"{API_URL}/predict",
        json={"features": dummy_features, "model": "random_forest"},
        timeout=10
    )
    body = r.json()

    check("Predict returns 200",
          r.status_code == 200)

    # test #5  now expects 'prediction' (was 'label' before fix)
    check("Response contains 'prediction'",
          "prediction" in body,
          str(list(body.keys())))

    # test #7  'prediction' is a binary integer
    check("'prediction' is binary int (0 or 1)",
          body.get("prediction") in (0, 1),
          str(body.get("prediction")))

    check("Response contains 'score'",
          "score" in body)

    check("'score' is float between 0 and 1",
          isinstance(body.get("score"), float) and 0.0 <= body.get("score", -1) <= 1.0,
          str(body.get("score")))

    check("Response contains 'risk_level'",
          "risk_level" in body)

    check("Response contains 'model_used'",
          "model_used" in body)

except Exception as e:
    for t in ["Predict returns 200", "Contains 'prediction'",
              "prediction is binary int", "Contains 'score'",
              "score is float 0-1", "Contains 'risk_level'",
              "Contains 'model_used'"]:
        check(t, False, str(e))


# 3 Input validation

print("\n[3] Input Validation")

try:
    # test #11  wrong feature count should now return 422 (Pydantic validator)
    r_bad = requests.post(
        f"{API_URL}/predict",
        json={"features": [0.0] * 10, "model": "random_forest"},
        timeout=5
    )
    check("Wrong feature count returns 422",
          r_bad.status_code == 422,
          f"got {r_bad.status_code}")
except Exception as e:
    check("Wrong feature count returns 422", False, str(e))

try:
    # unknown model name should return 404
    r_bad2 = requests.post(
        f"{API_URL}/predict",
        json={"features": dummy_features, "model": "nonexistent_model"},
        timeout=5
    )
    check("Unknown model name returns 404",
          r_bad2.status_code == 404,
          f"got {r_bad2.status_code}")
except Exception as e:
    check("Unknown model name returns 404", False, str(e))


# 4 File system and model files

print("\n[4] File System and Model Files")

files_to_check = [
    ("models_saved/random_forest.pkl",       "Random Forest model"),
    ("models_saved/xgboost.pkl",             "XGBoost model"),
    ("models_saved/mlp.pkl",                 "MLP model"),
    ("models_saved/isolation.pkl",           "Isolation Forest model"),
    ("models_saved/autoencoder_model.keras", "Autoencoder model"),
    ("models_saved/scaler.pkl",              "Scaler"),
    ("models_saved/feature_columns.pkl",     "Feature columns"),
    ("data_cache/train_data.npz",            "Train data cache"),
    ("data_cache/test_data.npz",             "Test data cache"),
]

for path, label in files_to_check:
    exists = os.path.exists(path)
    size   = os.path.getsize(path) // 1024 if exists else 0
    check(f"{label} exists", exists, f"{size}KB" if exists else path)


# 5 Model integrity

print("\n[5] Model Integrity")

try:
    rf = joblib.load("models_saved/random_forest.pkl")
    sc = joblib.load("models_saved/scaler.pkl")
    fc = joblib.load("models_saved/feature_columns.pkl")

    check("Random Forest has predict_proba",
          hasattr(rf, "predict_proba"))

    dummy = np.zeros((1, len(fc)))
    prob  = rf.predict_proba(dummy)[0][1]
    check("Random Forest predicts on dummy input",
          0.0 <= prob <= 1.0, f"prob={prob:.4f}")

    check("Feature columns count is 78",
          len(fc) == 78, f"got {len(fc)}")

except Exception as e:
    check("Model integrity check",  False, str(e))
    check("Predict on dummy",       False, str(e))
    check("Feature columns == 78",  False, str(e))


# 6 Security log format

print("\n[6] Security Log Format")

log_path = "logs/security.log"
check("Log file exists", os.path.exists(log_path), log_path)

if os.path.exists(log_path):
    with open(log_path) as f:
        lines = [l.strip() for l in f if l.strip()]

    check("Log file has entries",
          len(lines) > 0, f"{len(lines)} lines")

    if lines:
        last = lines[-1]
        check("Log line contains 'Severity='",
              "Severity=" in last, last[:80])
        check("Log line contains 'Score='",
              "Score=" in last, last[:80])
    else:
        check("Log line contains 'Severity='", False, "no lines")
        check("Log line contains 'Score='",    False, "no lines")
else:
    check("Log file has entries",          False, "file missing")
    check("Log line contains 'Severity='", False, "file missing")
    check("Log line contains 'Score='",    False, "file missing")


# summary

passed = sum(1 for _, s, _ in results if s == "PASS")
total  = len(results)

print(f"\n{'='*50}")
print(f"  Result: {passed}/{total} tests passed")
print(f"{'='*50}")

if passed == total:
    print("  All tests passed.")
else:
    print("  Failed tests:")
    for name, status, detail in results:
        if status == "FAIL":
            print(f"    [FAIL] {name}  {detail}")

sys.exit(0 if passed == total else 1)