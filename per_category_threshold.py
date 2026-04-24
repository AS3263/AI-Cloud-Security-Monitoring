import warnings
warnings.filterwarnings('ignore')
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_recall_curve, f1_score,
    precision_score, recall_score, average_precision_score
)

CATEGORY_FILES = {
    "FTP/SSH BruteForce": [
        "Data/raw/CICIDS 2018/02-14-2018.csv"
    ],
    "Web/XSS BruteForce": [
        "Data/raw/CICIDS 2018/02-15-2018.csv"
    ],
    "SQL Injection": [
        "Data/raw/CICIDS 2018/02-16-2018.csv"
    ],
    "DoS Attacks": [
        "Data/raw/CICIDS 2018/02-20-2018.csv",
        "Data/raw/CICIDS 2018/02-21-2018.csv",
    ],
    "DDoS Attacks": [
        "Data/raw/CICIDS 2018/02-22-2018.csv",
        "Data/raw/CICIDS 2018/02-23-2018.csv",
    ],
    "Infiltration": [
        "Data/raw/CICIDS 2018/02-28-2018.csv"
    ],
    "Bot": [
        "Data/raw/CICIDS 2018/03-01-2018.csv",
        "Data/raw/CICIDS 2018/03-02-2018.csv",
    ],
}

SAMPLE_PER_CATEGORY = 50_000
GLOBAL_THRESHOLD    = 0.02
OUTPUT_PKL          = "models_saved/per_category_thresholds.pkl"
OUTPUT_PLOT         = "results/per_category_thresholds.png"

os.makedirs("results", exist_ok=True)

print("\nLoading model assets...")
rf_model        = joblib.load("models_saved/random_forest.pkl")
scaler          = joblib.load("models_saved/scaler.pkl")
feature_columns = joblib.load("models_saved/feature_columns.pkl")
print(f"  RF model loaded | {len(feature_columns)} features")


def _load_category(file_list, sample_n):

    dfs = []
    for path in file_list:
        if not os.path.exists(path):
            print(f"  Not found: {path}")
            continue
        df = pd.read_csv(path, low_memory=False, nrows=sample_n)
        df.columns = df.columns.str.strip()
        dfs.append(df)

    if not dfs:
        return None, None

    df = pd.concat(dfs, ignore_index=True)

    y = df['Label'].astype(str).str.strip().apply(
        lambda x: 0 if x.lower() == 'benign' else 1
    ).values

    drop_cols = ['Label', 'Timestamp', 'Flow ID', 'Src IP', 'Dst IP',
                 'Src Port', 'Dst Port', 'Protocol']
    df = df.drop(columns=drop_cols, errors='ignore')
    df = df.apply(pd.to_numeric, errors='coerce')
    df = df.reindex(columns=feature_columns, fill_value=0)
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

    X = scaler.transform(df)
    y = y[:len(X)]

    if sample_n and len(X) > sample_n:
        idx = np.random.choice(len(X), sample_n, replace=False)
        X, y = X[idx], y[idx]

    return X, y


def find_best_threshold(probs, y_true, beta=1.0):
    precision_arr, recall_arr, thresholds = precision_recall_curve(y_true, probs)

    denom  = (beta**2 * precision_arr + recall_arr)
    denom  = np.where(denom == 0, 1e-10, denom)
    fbeta  = (1 + beta**2) * (precision_arr * recall_arr) / denom
    best_idx = np.argmax(fbeta[:-1])

    return float(thresholds[best_idx]), float(fbeta[best_idx])


print("\n" + "="*60)
print("  Per-Category Threshold Calibration")
print("="*60)

category_thresholds  = {}
before_after_results = {}

for category, files in CATEGORY_FILES.items():
    print(f"\n{category}")

    X, y = _load_category(files, SAMPLE_PER_CATEGORY)

    if X is None or y is None or y.sum() == 0:
        print(f"  Skipped — no data or no attacks")
        category_thresholds[category] = GLOBAL_THRESHOLD
        continue

    attack_count = int(y.sum())
    attack_ratio = attack_count / len(y)
    print(f"  Flows: {len(y):,}  |  Attacks: {attack_count:,}  "
          f"({attack_ratio*100:.2f}% base rate)")

    probs = rf_model.predict_proba(X)[:, 1]

    # before  global threshold
    preds_before = (probs >= GLOBAL_THRESHOLD).astype(int)
    prec_before  = precision_score(y, preds_before, zero_division=0)
    rec_before   = recall_score(y, preds_before,    zero_division=0)
    f1_before    = f1_score(y, preds_before,         zero_division=0)

    # find best threshold using F2 (recall-weighted)
    best_thresh, best_fbeta = find_best_threshold(probs, y, beta=2.0)

    # after  per-category threshold
    preds_after = (probs >= best_thresh).astype(int)
    prec_after  = precision_score(y, preds_after, zero_division=0)
    rec_after   = recall_score(y, preds_after,    zero_division=0)
    f1_after    = f1_score(y, preds_after,         zero_division=0)

    category_thresholds[category] = best_thresh

    before_after_results[category] = {
        "base_rate":     attack_ratio,
        "n_attacks":     attack_count,
        "global_thresh": GLOBAL_THRESHOLD,
        "global_prec":   prec_before,
        "global_rec":    rec_before,
        "global_f1":     f1_before,
        "opt_thresh":    best_thresh,
        "opt_prec":      prec_after,
        "opt_rec":       rec_after,
        "opt_f1":        f1_after,
    }

    print(f"\n  Global  threshold={GLOBAL_THRESHOLD:.3f}: "
          f"Prec={prec_before:.3f}  Rec={rec_before:.3f}  F1={f1_before:.3f}")
    print(f"  Optimal threshold={best_thresh:.3f}: "
          f"Prec={prec_after:.3f}  Rec={rec_after:.3f}  F1={f1_after:.3f}")
    print(f"  F1 change: {f1_before:.3f} -> {f1_after:.3f} "
          f"(+{f1_after - f1_before:.3f})")

# save thresholds
joblib.dump(category_thresholds, OUTPUT_PKL)
print(f"\nThresholds saved to: {OUTPUT_PKL}")
print("\nPer-category thresholds:")
for cat, thresh in category_thresholds.items():
    print(f"  {cat:<25} -> {thresh:.4f}")

# before/after bar chart  figure 5.11
cats       = list(before_after_results.keys())
f1_before_ = [before_after_results[c]["global_f1"] for c in cats]
f1_after_  = [before_after_results[c]["opt_f1"]    for c in cats]

x = np.arange(len(cats))
w = 0.35

fig, ax = plt.subplots(figsize=(13, 6), facecolor='#0d1117')
ax.set_facecolor('#0d1117')

bars1 = ax.bar(x - w/2, f1_before_, w,
               label=f'Global threshold={GLOBAL_THRESHOLD}',
               color='#ef5350', alpha=0.85)
bars2 = ax.bar(x + w/2, f1_after_,  w,
               label='Per-category optimal threshold',
               color='#66bb6a', alpha=0.85)

ax.set_xticks(x)
ax.set_xticklabels(cats, rotation=20, ha='right', color='white', fontsize=10)
ax.set_ylabel("F1 Score", color='white')
ax.set_ylim(0, 1.05)
ax.set_title(
    "Figure 5.11: Per-Category Threshold Calibration — F1 Before vs After\n"
    "(Random Forest, CICIDS 2018  threshold optimised per attack category)",
    color='white', fontsize=13
)
ax.tick_params(colors='white')
ax.legend(fontsize=10, facecolor='#1a1a2e', labelcolor='white')

for bar in bars1:
    h = bar.get_height()
    if h > 0.01:
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.02,
                f'{h:.3f}', ha='center', va='bottom',
                color='white', fontsize=8)

for bar in bars2:
    h = bar.get_height()
    if h > 0.01:
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.02,
                f'{h:.3f}', ha='center', va='bottom',
                color='white', fontsize=8)

plt.tight_layout()
plt.savefig(OUTPUT_PLOT, dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f"Plot saved to: {OUTPUT_PLOT}")

# summary table
print("\n" + "="*75)
print(f"  {'Category':<25} {'Base Rate':>10} {'Before F1':>10} "
      f"{'Thresh':>8} {'After F1':>10} {'Gain':>8}")
print("="*75)

for cat, res in before_after_results.items():
    gain = res['opt_f1'] - res['global_f1']
    print(
        f"  {cat:<25} {res['base_rate']*100:>9.2f}% "
        f"{res['global_f1']:>10.3f} "
        f"{res['opt_thresh']:>8.4f} "
        f"{res['opt_f1']:>10.3f} "
        f"{('+'+str(round(gain,3))) if gain > 0 else str(round(gain,3)):>8}"
    )
print("="*75)

print("Per-category threshold calibration complete")
print("   Add models_saved/per_category_thresholds.pkl")
print("   Add results/per_category_thresholds.png as Figure 5.11")