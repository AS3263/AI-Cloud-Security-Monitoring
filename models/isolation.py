import numpy as np
from sklearn.ensemble import IsolationForest


def train_isolation_forest(data):

    print("Training Isolation Forest...")

    model = IsolationForest(
        n_estimators=100,
        contamination=0.05,
        random_state=42,
        n_jobs=-1
    )

    model.fit(data)

    print("Model trained successfully.")

    # Detect anomalies
    predictions = model.predict(data)

    anomaly_count = sum(predictions == -1)
    normal_count = sum(predictions == 1)

    print("Normal instances:", normal_count)
    print("Anomalies detected:", anomaly_count)

    return model


def predict_isolation(model, X):
    y_pred = model.predict(X)
    return np.where(y_pred == -1, 1, 0)