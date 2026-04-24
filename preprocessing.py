import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


# metadata columns
_DROP_COLS = ['Label', 'Timestamp', 'Flow ID', 'Src IP', 'Dst IP',
              'Src Port', 'Dst Port', 'Protocol']


def _label_series(df: pd.DataFrame) -> pd.Series:
    #Binary labels: 0 = Benign, 1 = Attack.
    return df['Label'].apply(lambda x: 0 if str(x).strip() == 'Benign' else 1)


def _clean_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.drop(columns=_DROP_COLS, errors='ignore')
    df = df.apply(pd.to_numeric, errors='coerce')
    df = df.dropna(axis=1, how='all')
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


def preprocess_train(file_paths: list):
    dfs = []

    for path in file_paths:
        print(f"  Loading {path}")
        df = pd.read_csv(path, low_memory=False)
        df.columns = df.columns.str.strip()
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)
    print(f"  Combined raw shape: {df.shape}")

    y  = _label_series(df)
    df = _clean_features(df)

    # drop rows that still have NaN after column removal
    valid_mask = ~df.isnull().any(axis=1)
    df         = df[valid_mask]
    y          = y.loc[df.index]

    print(f"  Cleaned shape: {df.shape}")
    print(f"  Attack rows:   {int(y.sum())}  ({y.mean()*100:.1f}%)")

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(df)

    return X_scaled, y.values, scaler, df.columns


def preprocess_test(file_paths: list, scaler: StandardScaler, feature_columns):
    X_all = []
    y_all = []

    for path in file_paths:
        print(f"  Processing (chunks): {path}")

        for chunk in pd.read_csv(path, chunksize=200_000, low_memory=False):

            chunk.columns = chunk.columns.str.strip()

            labels = _label_series(chunk)

            chunk  = chunk.drop(columns=_DROP_COLS, errors='ignore')
            chunk  = chunk.apply(pd.to_numeric, errors='coerce')
            chunk  = chunk.dropna(axis=1, how='all')

            # align to training columns — missing columns become 0
            chunk  = chunk.reindex(columns=feature_columns, fill_value=0)

            chunk.replace([np.inf, -np.inf], np.nan, inplace=True)
            chunk.fillna(0, inplace=True)

            labels = labels.loc[chunk.index]

            if len(chunk) == 0:
                continue

            X_scaled = scaler.transform(chunk)

            X_all.append(X_scaled)
            y_all.append(labels.values)

    X_final = np.vstack(X_all)
    y_final = np.concatenate(y_all)

    print(f"  Final test shape: {X_final.shape}")
    print(f"  Attack rows:      {int(y_final.sum())}  ({y_final.mean()*100:.1f}%)")

    return X_final, y_final