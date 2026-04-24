from sklearn.neural_network import MLPClassifier


def train_mlp(X_train, y_train):

    print("\n🔹 Training MLP...")

    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        max_iter=20
    )

    model.fit(X_train, y_train)

    return model
