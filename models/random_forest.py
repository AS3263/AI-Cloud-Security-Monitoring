from sklearn.ensemble import RandomForestClassifier
import numpy as np


def train_random_forest(X, y):

    print("Training Random Forest with class_weight='balanced'...")

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=20,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    )

    model.fit(X, y)

    print("Random Forest trained successfully.")

    return model
