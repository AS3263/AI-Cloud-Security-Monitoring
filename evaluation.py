from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score)
import numpy as np


# default evaluation used for isolation forest, autoencoder, and supervised models
def evaluate_model(name, model, X, y_true, predict_func=None):

    print("\n" + "="*30)
    print(name)
    print("="*30)

    if predict_func:
        y_pred = predict_func(model, X)
        roc_input = y_pred
    else:
        y_pred = model.predict(X)
        if hasattr(model, "predict_proba"):
            roc_input = model.predict_proba(X)[:, 1]
        else:
            roc_input = y_pred

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    if len(np.unique(y_true)) > 1:
        print("ROC-AUC:", roc_auc_score(y_true, roc_input))
    else:
        print("ROC-AUC: not defined (only one class present)")


# threshold-based evaluation /supervised models only
def evaluate_with_threshold(name, model, X, y_true, threshold=0.3):

    print("\n" + "="*30)
    print(f"{name} (threshold={threshold})")
    print("="*30)

    probs  = model.predict_proba(X)[:, 1]
    y_pred = (probs >= threshold).astype(int)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    print("ROC-AUC:", roc_auc_score(y_true, probs))