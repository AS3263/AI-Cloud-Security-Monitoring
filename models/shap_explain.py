import os
import shap
import joblib
import numpy as np
import matplotlib.pyplot as plt


def explain_random_forest(model, X_sample, feature_names):

    print("\n🔹 Running SHAP Explainability...")

    shap_path = "models_saved/rf_shap_values.pkl"

    # Load or Compute SHAP
    if os.path.exists(shap_path):
        print("Loading saved SHAP values...")
        shap_values = joblib.load(shap_path)
    else:
        print("Computing SHAP values (first time only)...")
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)

        joblib.dump(shap_values, shap_path)
        print("SHAP values saved.")


    # Handle Binary Classification Output
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # class 1 = attack
    elif len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 1]


    # Summary Scatter Plot
    plt.figure()
    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=feature_names,
        show=False
    )
    plt.savefig("models_saved/rf_shap_summary.png")
    plt.close()


    # Bar Plot
    plt.figure()
    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=feature_names,
        plot_type="bar",
        show=False
    )
    plt.savefig("models_saved/rf_shap_bar.png")
    plt.close()

    print("SHAP plots saved to models_saved/")
