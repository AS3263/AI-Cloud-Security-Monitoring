import os
import joblib

from models.isolation         import train_isolation_forest, predict_isolation
from models.random_forest     import train_random_forest
from models.xgboost_model     import train_xgboost
from models.mlp_model         import train_mlp
from models.autoencoder_model import train_autoencoder, predict_autoencoder
from models.shap_explain      import explain_random_forest

from evaluation import evaluate_model, evaluate_with_threshold


def run_full_mode(
    X_train,
    y_train,
    X_test,
    y_test,
    feature_columns,
    force_retrain: bool = False,
):

    #Train or load every model, evaluate on the test set,and return the primary deployment model (Random Forest).

    print("\nFull mode: training and evaluating all models")
    os.makedirs("models_saved", exist_ok=True)

    # isolation forest — train on benign traffic only
    iso_path = "models_saved/isolation.pkl"

    if os.path.exists(iso_path) and not force_retrain:
        print("  Loading cached Isolation Forest...")
        iso_model = joblib.load(iso_path)
    else:
        print("  Training Isolation Forest...")
        X_train_iso = X_train[y_train == 0]
        iso_model   = train_isolation_forest(X_train_iso)
        joblib.dump(iso_model, iso_path)

    evaluate_model("Isolation Forest", iso_model, X_test, y_test, predict_isolation)

    # random forest
    rf_path = "models_saved/random_forest.pkl"

    if os.path.exists(rf_path) and not force_retrain:
        print("  Loading cached Random Forest...")
        rf_model = joblib.load(rf_path)
    else:
        print("  Training Random Forest...")
        rf_model = train_random_forest(X_train, y_train)
        joblib.dump(rf_model, rf_path)

    evaluate_with_threshold("Random Forest", rf_model, X_test, y_test, threshold=0.02)

    # shap explanations
    print("  Generating SHAP explanations (5,000 row sample)...")
    explain_random_forest(rf_model, X_test[:5000], feature_columns)

    # xgboost
    xgb_path = "models_saved/xgboost.pkl"

    if os.path.exists(xgb_path) and not force_retrain:
        print("  Loading cached XGBoost...")
        xgb_model = joblib.load(xgb_path)
    else:
        print("  Training XGBoost...")
        xgb_model = train_xgboost(X_train, y_train)
        joblib.dump(xgb_model, xgb_path)

    evaluate_with_threshold("XGBoost", xgb_model, X_test, y_test, threshold=0.002)

    # mlp
    mlp_path = "models_saved/mlp.pkl"

    if os.path.exists(mlp_path) and not force_retrain:
        print("  Loading cached MLP...")
        mlp_model = joblib.load(mlp_path)
    else:
        print("  Training MLP...")
        mlp_model = train_mlp(X_train, y_train)
        joblib.dump(mlp_model, mlp_path)

    evaluate_model("MLP", mlp_model, X_test, y_test)

    # autoencoder  lazy import so TF is optional
    ae_model_path     = "models_saved/autoencoder_model.keras"
    ae_threshold_path = "models_saved/autoencoder_threshold.pkl"

    ae_cache_ok = (
        os.path.exists(ae_model_path)
        and os.path.exists(ae_threshold_path)
        and not force_retrain
    )

    try:
        from tensorflow.keras.models import load_model as keras_load

        if ae_cache_ok:
            print("  Loading cached Autoencoder...")
            ae_model     = keras_load(ae_model_path)
            ae_threshold = joblib.load(ae_threshold_path)
        else:
            print("  Training Autoencoder...")
            ae_model, ae_threshold = train_autoencoder(X_train, y_train)
            ae_model.save(ae_model_path)
            joblib.dump(ae_threshold, ae_threshold_path)

        evaluate_model(
            "Autoencoder",
            ae_model,
            X_test,
            y_test,
            lambda m, X: predict_autoencoder(m, ae_threshold, X),
        )

    except ImportError:
        print("  TensorFlow not found — skipping Autoencoder.")

    return rf_model