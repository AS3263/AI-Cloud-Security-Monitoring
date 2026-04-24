import pickle, os, warnings
import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

warnings.filterwarnings('ignore')


def train_ensemble(rf_model, xgb_model, mlp_model, X_train, y_train):

    print("Training Ensemble (Soft Voting: RF + XGBoost + MLP)...")

    ensemble = VotingClassifier(
        estimators=[
            ('rf', rf_model),
            ('xgb', xgb_model),
            ('mlp', mlp_model),
        ],
        voting='soft',
        weights=[3, 2, 1],  # RF gets highest weight — best single-model performer
        n_jobs=-1
    )

    ensemble.fit(X_train, y_train)
    print("   Ensemble trained")
    return ensemble


def evaluate_ensemble(ensemble, X_test, y_test, threshold=0.02):

    probs = ensemble.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)

    results = {
        'accuracy': accuracy_score(y_test, preds),
        'precision': precision_score(y_test, preds, zero_division=0),
        'recall': recall_score(y_test, preds, zero_division=0),
        'f1': f1_score(y_test, preds, zero_division=0),
        'threshold': threshold,
    }

    print(f"\nEnsemble Results (threshold={threshold}):")
    print(f"  Accuracy:  {results['accuracy']:.4f}")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall:    {results['recall']:.4f}")
    print(f"  F1 Score:  {results['f1']:.4f}")

    return results, probs


def save_ensemble(ensemble, path='models_saved/ensemble.pkl'):
    os.makedirs('models_saved', exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(ensemble, f)
    print(f"   Ensemble saved: {path}")


def load_ensemble(path='models_saved/ensemble.pkl'):
    with open(path, 'rb') as f:
        return pickle.load(f)


# Standalone usage
if __name__ == '__main__':
    import numpy as np

    print("Loading data and base models...")
    data = np.load('data_cache/train_data.npz', allow_pickle=True)
    X_train = data['X_train']
    y_train = data['y_train']

    test_data = np.load('data_cache/test_data.npz', allow_pickle=True)
    X_test = test_data['X_test']
    y_test = test_data['y_test']

    # Subsample for speed
    MAX = 300_000
    if len(X_train) > MAX:
        idx = np.random.choice(len(X_train), MAX, replace=False)
        X_train = X_train[idx];
        y_train = y_train[idx]
    if len(X_test) > 200_000:
        idx = np.random.choice(len(X_test), 200_000, replace=False)
        X_test = X_test[idx];
        y_test = y_test[idx]

    with open('models_saved/random_forest.pkl', 'rb') as f:
        rf = pickle.load(f)
    with open('models_saved/xgboost.pkl', 'rb') as f:
        xgb = pickle.load(f)
    with open('models_saved/mlp.pkl', 'rb') as f:
        mlp = pickle.load(f)

    ensemble = train_ensemble(rf, xgb, mlp, X_train, y_train)
    results, _ = evaluate_ensemble(ensemble, X_test, y_test, threshold=0.02)
    save_ensemble(ensemble)
    print("\nDone. Add 'Ensemble (Soft Voting)' row to Table 5.1 in your report.")