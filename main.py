import warnings
warnings.filterwarnings('ignore')
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import joblib
import numpy as np

from config_loader import load_config
from preprocessing import preprocess_train, preprocess_test
from realtime import run_realtime_monitoring, FILE_ATTACK_HINT
from model_manager import run_full_mode


# LOAD CONFIG
config = load_config()

MODE             = config["system"]["mode"]
FORCE_RETRAIN    = config["runtime"]["force_retrain"]
MAX_TEST_SAMPLES = config["runtime"]["max_test_samples"]

print(f"\n System running in {MODE.upper()} mode")


# CREATE REQUIRED FOLDERS
os.makedirs("models_saved", exist_ok=True)
os.makedirs("data_cache",   exist_ok=True)
os.makedirs("logs",         exist_ok=True)
os.makedirs("results",      exist_ok=True)


# CICIDS 2018  TRAINING FILES
train_files = [
    "Data/raw/CICIDS 2018/02-14-2018.csv",   # FTP-BruteForce, SSH-Bruteforce
    "Data/raw/CICIDS 2018/02-15-2018.csv",   # Brute Force -Web, XSS
    "Data/raw/CICIDS 2018/02-16-2018.csv",   # SQL Injection
    "Data/raw/CICIDS 2018/02-21-2018.csv",   # DoS (SlowLoris, Hulk, GoldenEye)
    "Data/raw/CICIDS 2018/02-22-2018.csv",   # DoS + DDoS LOIC-HTTP
    "Data/raw/CICIDS 2018/02-23-2018.csv",   # DDoS LOIC-UDP, HOIC
]


# CICIDS 2018 TEST FILES
test_files = [
    "Data/raw/CICIDS 2018/02-20-2018.csv",   # DoS attacks
    "Data/raw/CICIDS 2018/02-28-2018.csv",   # Infiltration
    "Data/raw/CICIDS 2018/03-01-2018.csv",   # Bot
    "Data/raw/CICIDS 2018/03-02-2018.csv",   # Bot
]


# REAL-TIME SIMULATION FILES  ALL ATTACK TYPES
REALTIME_FILES = [
    "Data/raw/CICIDS 2018/02-14-2018.csv",   # FTP/SSH BruteForce
    "Data/raw/CICIDS 2018/02-15-2018.csv",   # Web/XSS BruteForce
    "Data/raw/CICIDS 2018/02-16-2018.csv",   # SQL Injection
    "Data/raw/CICIDS 2018/02-22-2018.csv",   # DoS + DDoS LOIC-HTTP
    "Data/raw/CICIDS 2018/02-23-2018.csv",   # DDoS LOIC-UDP / HOIC
    "Data/raw/CICIDS 2018/02-28-2018.csv",   # Infiltration
    "Data/raw/CICIDS 2018/03-02-2018.csv",   # Bot
]


# PREPROCESSING  (cached after first run)


train_cache   = "data_cache/train_data.npz"
test_cache    = "data_cache/test_data.npz"
scaler_path   = "models_saved/scaler.pkl"
features_path = "models_saved/feature_columns.pkl"

cache_exists = all(
    os.path.exists(p)
    for p in [train_cache, test_cache, scaler_path, features_path]
)

if cache_exists and not FORCE_RETRAIN:
    print("\n Loading cached preprocessed data...")
    train_data      = np.load(train_cache)
    X_train         = train_data["X_train"]
    y_train         = train_data["y_train"]
    test_data       = np.load(test_cache)
    X_test          = test_data["X_test"]
    y_test          = test_data["y_test"]
    scaler          = joblib.load(scaler_path)
    feature_columns = joblib.load(features_path)

else:
    print("\n Preprocessing Data (first run — this may take a while)...")
    missing = [f for f in train_files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(
            "Missing CICIDS 2018 training files:\n" + "\n".join(missing)
        )
    X_train, y_train, scaler, feature_columns = preprocess_train(train_files)
    X_test,  y_test = preprocess_test(test_files, scaler, feature_columns)
    np.savez_compressed(train_cache, X_train=X_train, y_train=y_train)
    np.savez_compressed(test_cache,  X_test=X_test,   y_test=y_test)
    joblib.dump(scaler,          scaler_path)
    joblib.dump(feature_columns, features_path)
    print(" Preprocessed data cached.")

print(f"Train shape : {X_train.shape}  |  Attacks: {int(y_train.sum())}")
print(f"Test  shape : {X_test.shape}")


# LIMIT TEST SIZE

if len(X_test) > MAX_TEST_SAMPLES:
    idx    = np.random.choice(len(X_test), MAX_TEST_SAMPLES, replace=False)
    X_test = X_test[idx]
    y_test = y_test[idx]

print(f"Test size used : {X_test.shape}")

# MODEL TRAINING / LOADING

if MODE == "full":
    rf_model = run_full_mode(
        X_train, y_train, X_test, y_test,
        feature_columns, force_retrain=FORCE_RETRAIN
    )

else:
    deploy_model_name = config["model"]["deploy_model"]
    print(f"\n DEPLOY MODE: Loading {deploy_model_name.upper()} model")

    model_path_map = {
        "random_forest": "models_saved/random_forest.pkl",
        "xgboost":       "models_saved/xgboost.pkl",
        "mlp":           "models_saved/mlp.pkl",
        "isolation":     "models_saved/isolation.pkl",
        "autoencoder":   "models_saved/autoencoder_model.keras",
    }

    if deploy_model_name not in model_path_map:
        raise ValueError(f"Unknown deploy_model in config: '{deploy_model_name}'")

    model_path = model_path_map[deploy_model_name]

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Run with mode: full in config/config.yaml first."
        )

    if deploy_model_name == "autoencoder":
        from tensorflow.keras.models import load_model as keras_load
        rf_model = keras_load(model_path)
    else:
        rf_model = joblib.load(model_path)
        # Suppress [Parallel(n_jobs=4)] noise in logs — model was trained
        # with n_jobs=4 but inference doesn't need parallelism here
        if hasattr(rf_model, "n_jobs"):
            rf_model.n_jobs = -1  # use all CPU cores for inference

    print(f" {deploy_model_name} loaded from {model_path}")

# REAL-TIME MONITORING
available = [f for f in REALTIME_FILES if os.path.exists(f)]

if not available:
    print("\n No real-time files found — skipping monitoring.")
else:
    missing_rt = [f for f in REALTIME_FILES if not os.path.exists(f)]
    if missing_rt:
        print("\n  Some real-time files not found (skipped):")
        for m in missing_rt:
            print(f"   {m}")

    print(f"\n Starting Real-Time Simulation ({len(available)} files)...")
    print("   Attack types covered:")
    for f in available:
        fname = os.path.basename(f)
        print(f"   • {fname} → {FILE_ATTACK_HINT.get(fname, 'Unknown')}")

    run_realtime_monitoring(
        model=rf_model,
        scaler=scaler,
        feature_columns=feature_columns,
        file_paths=available,
        batch_size=1000,
        threshold=0.02,
    )

print("\n System execution completed successfully.")