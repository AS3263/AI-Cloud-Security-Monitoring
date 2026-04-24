import xgboost as xgb


def train_xgboost(X_train, y_train):

    print("\n🔹 Training XGBoost...")

    scale_pos = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos,
        eval_metric="logloss",
        use_label_encoder=False
    )

    model.fit(X_train, y_train)

    return model
