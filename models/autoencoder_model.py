import numpy as np
from tensorflow.keras import layers, models


def train_autoencoder(X_train, y_train):

    print("\n🔹 Training Autoencoder...")

    # Use only benign data
    X_benign = X_train[y_train == 0]

    input_dim = X_train.shape[1]

    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(input_dim, activation="linear")
    ])

    model.compile(optimizer="adam", loss="mse")

    model.fit(
        X_benign,
        X_benign,
        epochs=5,
        batch_size=256,
        verbose=1
    )


    #  Compute threshold correctly
    recon_train = model.predict(X_benign, verbose=0)
    train_mse = np.mean(np.power(X_benign - recon_train, 2), axis=1)

    threshold = np.percentile(train_mse, 95)
    print(f"Autoencoder threshold (95th percentile): {threshold}")

    return model, threshold


def predict_autoencoder(model, threshold, X, batch_size=50000):

    all_preds = []

    for i in range(0, len(X), batch_size):
        batch = X[i:i + batch_size]

        recon = model.predict(batch, verbose=0)
        mse = np.mean(np.power(batch - recon, 2), axis=1)

        preds = (mse > threshold).astype(int)
        all_preds.extend(preds)

    return np.array(all_preds)
