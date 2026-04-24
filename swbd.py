import warnings
warnings.filterwarnings('ignore')
import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

os.makedirs('results', exist_ok=True)

plt.rcParams.update({
    'figure.facecolor': '#0d1117', 'axes.facecolor': '#161b22',
    'axes.edgecolor':   '#30363d', 'axes.labelcolor': '#e6edf3',
    'xtick.color': '#8b949e',      'ytick.color': '#8b949e',
    'text.color':  '#e6edf3',      'grid.color':  '#21262d',
    'grid.alpha':  0.5,            'legend.facecolor': '#161b22',
    'font.size':   11,
})

print("Loading model assets...")
rf_model        = joblib.load("models_saved/random_forest.pkl")
scaler          = joblib.load("models_saved/scaler.pkl")
feature_columns = joblib.load("models_saved/feature_columns.pkl")
print(f"  RF model loaded  |  {len(feature_columns)} features")

# configuration
RF_THRESHOLD = 0.02
SAMPLE_N     = 50_000

BOT_FILES = [
    "Data/raw/CICIDS 2018/03-01-2018.csv",
    "Data/raw/CICIDS 2018/03-02-2018.csv",
]

DROP_COLS = ['Label', 'Timestamp', 'Flow ID', 'Src IP', 'Dst IP',
             'Src Port', 'Dst Port', 'Protocol']


# Find IAT feature indices in the 78-column feature set
feature_list = [str(c).strip() for c in feature_columns]

def find_feature(name):
    """Return index of feature by name, or None if not found."""
    for i, f in enumerate(feature_list):
        if f.strip().lower() == name.strip().lower():
            return i
    return None

IAT_MEAN_IDX = find_feature('Flow IAT Mean')
IAT_STD_IDX  = find_feature('Flow IAT Std')

print(f"\nIAT feature indices in scaled feature vector:")
print(f"  Flow IAT Mean -> index {IAT_MEAN_IDX}")
print(f"  Flow IAT Std  -> index {IAT_STD_IDX}")

if IAT_MEAN_IDX is None or IAT_STD_IDX is None:
    # fall back to searching by partial match
    for i, f in enumerate(feature_list):
        if 'iat' in f.lower() and 'mean' in f.lower() and 'flow' in f.lower():
            IAT_MEAN_IDX = i
        if 'iat' in f.lower() and 'std' in f.lower() and 'flow' in f.lower():
            IAT_STD_IDX = i
    print(f"  (partial match) Flow IAT Mean -> {IAT_MEAN_IDX}, Std -> {IAT_STD_IDX}")

if IAT_MEAN_IDX is None or IAT_STD_IDX is None:
    print("  IAT features not found by name. Using raw CSV columns directly.")


# Load data — keep raw IAT columns alongside scaled features
def load_bot_data(file_list, n):
    dfs = []
    for path in file_list:
        alt = path.replace('Data/raw', 'data/raw')
        actual = path if os.path.exists(path) else (alt if os.path.exists(alt) else None)
        if actual is None:
            print(f"  Not found: {path}")
            continue
        df = pd.read_csv(actual, nrows=n, low_memory=False)
        df.columns = df.columns.str.strip()
        dfs.append(df)

    if not dfs:
        return None, None, None, None

    df = pd.concat(dfs, ignore_index=True)

    y = df['Label'].astype(str).str.strip().apply(
            lambda x: 0 if x.lower() == 'benign' else 1).values

    # extract raw IAT columns before dropping — these are unscaled
    raw_iat_mean = pd.to_numeric(df.get('Flow IAT Mean', pd.Series([1.0]*len(df))),
                                 errors='coerce').fillna(1.0).values
    raw_iat_std  = pd.to_numeric(df.get('Flow IAT Std',  pd.Series([0.0]*len(df))),
                                 errors='coerce').fillna(0.0).values

    df_feat = df.drop(columns=DROP_COLS, errors='ignore')
    df_feat = df_feat.apply(pd.to_numeric, errors='coerce')
    df_feat = df_feat.reindex(columns=feature_columns, fill_value=0)
    df_feat = df_feat.replace([np.inf, -np.inf], np.nan).fillna(0)

    X = scaler.transform(df_feat)
    y = y[:len(X)]
    raw_iat_mean = raw_iat_mean[:len(X)]
    raw_iat_std  = raw_iat_std[:len(X)]

    if len(X) > n:
        idx = np.random.RandomState(42).choice(len(X), n, replace=False)
        X, y = X[idx], y[idx]
        raw_iat_mean = raw_iat_mean[idx]
        raw_iat_std  = raw_iat_std[idx]

    return X, y, raw_iat_mean, raw_iat_std


print("\nLoading bot traffic data...")
X, y, iat_mean_raw, iat_std_raw = load_bot_data(BOT_FILES, SAMPLE_N)

if X is None:
    print("No bot data found. Check file paths.")
    exit(1)

n_attacks = int(y.sum())
pi_k      = n_attacks / len(y)
print(f"  Flows: {len(y):,}  |  Bot attacks: {n_attacks:,}  ({pi_k*100:.1f}%)")

# compute CV using raw unscaled IAT values add small epsilon to avoid divide-by-zero
#
epsilon   = 1e-6
cv_raw    = iat_std_raw / (np.abs(iat_mean_raw) + epsilon)

print(f"\n  CV statistics across all flows:")
print(f"    Bot flows:    mean CV = {cv_raw[y==1].mean():.4f}  std = {cv_raw[y==1].std():.4f}")
print(f"    Benign flows: mean CV = {cv_raw[y==0].mean():.4f}  std = {cv_raw[y==0].std():.4f}")

# if raw IAT columns were zero/ not present, fall back to scaled features
if IAT_MEAN_IDX is not None and IAT_STD_IDX is not None:
    cv_scaled = np.abs(X[:, IAT_STD_IDX]) / (np.abs(X[:, IAT_MEAN_IDX]) + epsilon)
    print(f"\n  CV from scaled features:")
    print(f"    Bot flows:    mean CV = {cv_scaled[y==1].mean():.4f}")
    print(f"    Benign flows: mean CV = {cv_scaled[y==0].mean():.4f}")
    # use whichever has better separation
    sep_raw    = abs(cv_raw[y==1].mean()   - cv_raw[y==0].mean())
    sep_scaled = abs(cv_scaled[y==1].mean() - cv_scaled[y==0].mean())
    cv = cv_scaled if sep_scaled >= sep_raw else cv_raw
    source = "scaled features" if sep_scaled >= sep_raw else "raw CSV columns"
else:
    cv = cv_raw
    source = "raw CSV columns"

print(f"\n  Using CV from: {source}")
print(f"  CV separation (|bot_mean - benign_mean|): {abs(cv[y==1].mean() - cv[y==0].mean()):.4f}")


# Stage 1  RF only

rf_probs = rf_model.predict_proba(X)[:, 1]
rf_preds = (rf_probs >= RF_THRESHOLD).astype(int)

prec_rf = precision_score(y, rf_preds, zero_division=0)
rec_rf  = recall_score(y,  rf_preds, zero_division=0)
f1_rf   = f1_score(y,    rf_preds, zero_division=0)
cm_rf   = confusion_matrix(y, rf_preds)

print(f"\nStage 1 — RF only (t = {RF_THRESHOLD}):")
print(f"  Precision: {prec_rf:.4f}  Recall: {rec_rf:.4f}  F1: {f1_rf:.4f}")
tn_rf, fp_rf, fn_rf, tp_rf = cm_rf.ravel() if cm_rf.shape == (2,2) else (0,0,0,0)
print(f"  TP={tp_rf:,}  FP={fp_rf:,}  FN={fn_rf:,}  TN={tn_rf:,}")



# Stage 2  SWBD CV filter sweep

print(f"\nStage 2 — SWBD CV sweep:")
print(f"  {'cv_threshold':>13}  {'Prec':>8}  {'Rec':>8}  {'F1':>8}  {'F1 delta':>10}  {'FP reduced':>12}")
print("  " + "-"*65)

cv_thresholds = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0]
swbd_results  = []

for cv_thresh in cv_thresholds:
    # suppress RF-flagged flows that have HIGH CV (irregular - likely benign FP)
    # keep RF-flagged flows with LOW CV (regular - likely bot)
    swbd_preds = np.where(
        (rf_preds == 1) & (cv > cv_thresh),
        0,            # high CV flagged flow - suppress (likely FP)
        rf_preds      # everything else unchanged
    )

    prec_s = precision_score(y, swbd_preds, zero_division=0)
    rec_s  = recall_score(y,   swbd_preds, zero_division=0)
    f1_s   = f1_score(y,     swbd_preds, zero_division=0)
    cm_s   = confusion_matrix(y, swbd_preds)
    tn_s, fp_s, fn_s, tp_s = cm_s.ravel() if cm_s.shape == (2,2) else (0,0,0,0)
    fp_red = fp_rf - fp_s
    delta  = f1_s - f1_rf

    swbd_results.append({
        'cv_thresh': cv_thresh,
        'prec': prec_s, 'rec': rec_s, 'f1': f1_s,
        'delta': delta, 'fp_red': fp_red,
        'tp': tp_s, 'fp': fp_s, 'fn': fn_s, 'tn': tn_s,
    })
    print(f"  {cv_thresh:>13.1f}  {prec_s:>8.4f}  {rec_s:>8.4f}  {f1_s:>8.4f}  "
          f"{delta:>+10.4f}  {fp_red:>12,}")

best = max(swbd_results, key=lambda r: r['f1'])
print(f"\n  Best cv_threshold = {best['cv_thresh']:.1f}:  F1 = {best['f1']:.4f}  "
      f"(RF baseline = {f1_rf:.4f},  delta = {best['delta']:+.4f})")
print(f"  FP reduction: {best['fp_red']:,} fewer false positives")
print(f"  TP={best['tp']:,}  FP={best['fp']:,}  FN={best['fn']:,}  TN={best['tn']:,}")


# Figure 5.13
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(
    'Figure 5.13: Sliding-Window Bot Detector v2 (SWBD) — CV Filter Evaluation\n'
    f'(CICIDS 2018 Bot category, CV = IAT_Std / IAT_Mean, n = {SAMPLE_N:,})',
    fontsize=13, color='#e6edf3'
)

cv_vals = [r['cv_thresh'] for r in swbd_results]
precs   = [r['prec']      for r in swbd_results]
recs    = [r['rec']       for r in swbd_results]
f1s     = [r['f1']        for r in swbd_results]

# panel 1 — metrics vs cv threshold
axes[0].plot(cv_vals, precs, 'o-', color='#f0883e', lw=2, label='Precision')
axes[0].plot(cv_vals, recs,  's-', color='#3fb950', lw=2, label='Recall')
axes[0].plot(cv_vals, f1s,   '^-', color='#58a6ff', lw=2.5, label='F1 Score')
axes[0].axhline(y=f1_rf, color='#f85149', linestyle='--', lw=1.5,
                label=f'RF baseline F1 = {f1_rf:.3f}')
if best['delta'] != 0:
    axes[0].axvline(x=best['cv_thresh'], color='#ffa657', linestyle=':',
                    lw=1.5, label=f'Best CV = {best["cv_thresh"]}')
axes[0].set_xlabel('CV threshold (suppress if CV > threshold)', fontsize=12)
axes[0].set_ylabel('Score', fontsize=12)
axes[0].set_title('Precision / Recall / F1 vs CV threshold', fontsize=12, color='#58a6ff')
axes[0].legend(fontsize=10)
axes[0].grid(True)
axes[0].set_ylim([0.0, 1.05])
axes[0].set_xscale('log')

# panel 2 — RF vs best SWBD
labels    = ['RF (stage 1 only)', f'SWBD (CV>{best["cv_thresh"]:.0f})']
prec_vals = [prec_rf, best['prec']]
rec_vals  = [rec_rf,  best['rec']]
f1_vals   = [f1_rf,   best['f1']]

x  = np.arange(len(labels))
bw = 0.25

bars_p = axes[1].bar(x - bw,  prec_vals, bw, label='Precision', color='#f0883e', alpha=0.85)
bars_r = axes[1].bar(x,       rec_vals,  bw, label='Recall',    color='#3fb950', alpha=0.85)
bars_f = axes[1].bar(x + bw,  f1_vals,   bw, label='F1 Score',  color='#58a6ff', alpha=0.85)

for bars in [bars_p, bars_r, bars_f]:
    for bar in bars:
        h = bar.get_height()
        if h > 0.01:
            axes[1].text(bar.get_x() + bar.get_width()/2, h + 0.005,
                         f'{h:.3f}', ha='center', fontsize=9, color='#e6edf3')

axes[1].set_xticks(x)
axes[1].set_xticklabels(labels, fontsize=11)
axes[1].set_ylabel('Score', fontsize=12)
axes[1].set_title('RF Only vs SWBD Two-Stage Pipeline', fontsize=12, color='#3fb950')
axes[1].legend(fontsize=10)
axes[1].grid(True, axis='y')
axes[1].set_ylim([0.0, 1.08])

plt.tight_layout()
plt.savefig('results/swbd_results.png', dpi=200, bbox_inches='tight',
            facecolor='#0d1117')
plt.close()
print("\nSaved: results/swbd_results.png  ->  Figure 5.13 in report")

