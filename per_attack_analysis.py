import os, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'figure.facecolor': '#0d1117', 'axes.facecolor': '#161b22',
    'axes.edgecolor': '#30363d', 'axes.labelcolor': '#e6edf3',
    'xtick.color': '#8b949e', 'ytick.color': '#8b949e',
    'text.color': '#e6edf3', 'grid.color': '#21262d',
    'grid.linestyle': '--', 'grid.alpha': 0.5,
    'legend.facecolor': '#161b22', 'legend.edgecolor': '#30363d',
    'font.size': 11,
})

os.makedirs('results', exist_ok=True)

RF_THRESHOLD = 0.02

print("Loading Random Forest and scaler...")
with open('models_saved/random_forest.pkl', 'rb') as f: rf     = pickle.load(f)
with open('models_saved/scaler.pkl',        'rb') as f: scaler = pickle.load(f)

scaler_n = scaler.n_features_in_
print(f"  Scaler expects: {scaler_n} features")

with open('models_saved/feature_columns.pkl', 'rb') as f:
    feature_cols_raw = pickle.load(f)
feature_cols_raw = [str(c).strip() for c in feature_cols_raw]

if len(feature_cols_raw) == scaler_n:
    feature_cols = feature_cols_raw
    print(f"  feature_columns.pkl matches scaler ({scaler_n} features)")
else:
    print(f"  feature_columns.pkl has {len(feature_cols_raw)} but scaler needs {scaler_n}")
    print(f"  Rebuilding feature list from training cache...")

    import glob
    csv_files = (
        glob.glob("data/raw/CICIDS 2018/*.csv") +
        glob.glob("Data/raw/CICIDS 2018/*.csv")
    )

    DROP_COLS_ALL = ['Label', 'Timestamp', 'Flow ID', 'Src IP', 'Dst IP',
                     'Src Port', 'Dst Port', 'Protocol',
                     ' Label', ' Timestamp', ' Flow ID']

    feature_cols = None
    for csv in csv_files:
        try:
            df_sample = pd.read_csv(csv, nrows=2, low_memory=False)
            df_sample.columns = df_sample.columns.str.strip()
            drop = [c for c in DROP_COLS_ALL if c in df_sample.columns]
            cols = [c for c in df_sample.columns if c not in drop]
            cols_numeric = df_sample[cols].apply(
                pd.to_numeric, errors='coerce').columns.tolist()
            if len(cols_numeric) == scaler_n:
                feature_cols = cols_numeric
                print(f"  Found {scaler_n} matching features from {csv}")
                break
        except Exception:
            continue

    if feature_cols is None:
        # pad or trim to match scaler if no CSV found
        print(f"  Using generic feature names (F_0 .. F_{scaler_n-1})")
        if len(feature_cols_raw) < scaler_n:
            feature_cols = feature_cols_raw + \
                [f'F_{i}' for i in range(scaler_n - len(feature_cols_raw))]
        else:
            feature_cols = feature_cols_raw[:scaler_n]

    with open('models_saved/feature_columns.pkl', 'wb') as f:
        pickle.dump(feature_cols, f, protocol=4)
    print(f"  Saved corrected feature_columns.pkl ({len(feature_cols)} features)")

print(f"  Using {len(feature_cols)} features for inference")

# one entry per attack category with its source file and MITRE tactic
ATTACK_FILES = {
    'FTP/SSH BruteForce': {
        'file': 'data/raw/CICIDS 2018/02-14-2018.csv',
        'attacks': ['FTP-BruteForce', 'SSH-Bruteforce'],
        'color': '#f0883e', 'tactic': 'Credential Access'
    },
    'Web/XSS BruteForce': {
        'file': 'data/raw/CICIDS 2018/02-15-2018.csv',
        'attacks': ['Brute Force -Web', 'Brute Force -XSS'],
        'color': '#fb8c00', 'tactic': 'Credential Access'
    },
    'SQL Injection': {
        'file': 'data/raw/CICIDS 2018/02-16-2018.csv',
        'attacks': ['SQL Injection'],
        'color': '#1e88e5', 'tactic': 'Initial Access'
    },
    'DoS Attacks': {
        'file': 'data/raw/CICIDS 2018/02-21-2018.csv',
        'attacks': ['DoS attacks-SlowHTTPTest', 'DoS attacks-Hulk',
                    'DoS attacks-GoldenEye', 'DoS attacks-Slowloris'],
        'color': '#d81b60', 'tactic': 'Impact'
    },
    'DDoS Attacks': {
        'file': 'data/raw/CICIDS 2018/02-22-2018.csv',
        'attacks': ['DDoS attacks-LOIC-HTTP', 'DDOS attack-LOIC-UDP',
                    'DDOS attack-HOIC'],
        'color': '#e53935', 'tactic': 'Impact'
    },
    'Infiltration': {
        'file': 'data/raw/CICIDS 2018/02-28-2018.csv',
        'attacks': ['Infilteration'],
        'color': '#00897b', 'tactic': 'Execution'
    },
    'Bot': {
        'file': 'data/raw/CICIDS 2018/03-02-2018.csv',
        'attacks': ['Bot'],
        'color': '#8e24aa', 'tactic': 'Command & Control'
    },
}

from sklearn.metrics import precision_score, recall_score, f1_score

DROP_COLS = ['Label', 'Timestamp', 'Flow ID', 'Src IP', 'Dst IP',
             'Src Port', 'Dst Port', 'Protocol']

results = []

print("\nEvaluating per-attack-type detection...")
print(f"{'Attack Category':<22} {'Samples':>8} {'Attacks':>8} "
      f"{'Recall':>8} {'Precision':>10} {'F1':>8}")
print("-" * 70)

for category, info in ATTACK_FILES.items():
    fpath = info['file']

    if not os.path.exists(fpath):
        fpath = fpath.replace('data/raw', 'Data/raw')
    if not os.path.exists(fpath):
        print(f"  File not found: {info['file']} — skipping")
        continue

    try:
        df = pd.read_csv(fpath, nrows=50000, low_memory=False)
        df.columns = df.columns.str.strip()

        label_col = 'Label'
        if label_col not in df.columns:
            print(f"  No Label column in {fpath}")
            continue

        labels_raw = df[label_col].str.strip()
        y = (labels_raw != 'Benign').astype(int)

        drop  = [c for c in DROP_COLS if c in df.columns]
        X_raw = df.drop(columns=drop)
        X_raw = X_raw.apply(pd.to_numeric, errors='coerce')
        X_raw.replace([np.inf, -np.inf], np.nan, inplace=True)
        X_raw.fillna(0, inplace=True)

        X_aligned = X_raw.reindex(columns=feature_cols, fill_value=0)
        X_scaled  = scaler.transform(X_aligned)

        probs = rf.predict_proba(X_scaled)[:, 1]
        preds = (probs >= RF_THRESHOLD).astype(int)

        n_total   = len(y)
        n_attacks = int(y.sum())

        if n_attacks == 0:
            print(f"  No attack flows found in {fpath}")
            continue

        rec = recall_score(y, preds, zero_division=0)
        pre = precision_score(y, preds, zero_division=0)
        f1  = f1_score(y, preds, zero_division=0)

        results.append({
            'category':  category,
            'color':     info['color'],
            'tactic':    info['tactic'],
            'n_total':   n_total,
            'n_attacks': n_attacks,
            'recall':    rec,
            'precision': pre,
            'f1':        f1,
        })

        print(f"  {category:<20} {n_total:>8,} {n_attacks:>8,} "
              f"{rec:>8.3f} {pre:>10.3f} {f1:>8.3f}")

    except Exception as e:
        print(f"  Error processing {category}: {e}")

if not results:
    print("\nNo files processed. Check your data/ path.")
    exit(1)

df_results = pd.DataFrame(results).sort_values('recall', ascending=True)

# figure 5.7  per-attack detection rates
print("\nGenerating Figure 5.7: Per-Attack Detection Rates...")

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('Figure 5.7: Per-Attack-Type Detection Performance — Random Forest (threshold=0.02)',
             fontsize=13, color='#e6edf3')

bars = axes[0].barh(df_results['category'], df_results['recall'],
                    color=df_results['color'], edgecolor='#30363d',
                    alpha=0.85, height=0.6)
for bar, val in zip(bars, df_results['recall']):
    axes[0].text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                 f'{val:.1%}', va='center', fontsize=11, color='#e6edf3',
                 fontweight='bold')

axes[0].set_xlabel('Recall (Attack Detection Rate)', fontsize=12)
axes[0].set_title('Recall by Attack Category', fontsize=12, color='#58a6ff')
axes[0].set_xlim([0, 1.15])
axes[0].axvline(x=0.9,  color='#f85149', linestyle='--', alpha=0.6, label='90% threshold')
axes[0].axvline(x=0.95, color='#3fb950', linestyle='--', alpha=0.6, label='95% threshold')
axes[0].legend(fontsize=10)
axes[0].grid(True, axis='x')

tactic_colors = {
    'Credential Access': '#f0883e',
    'Initial Access':    '#1e88e5',
    'Impact':            '#e53935',
    'Execution':         '#00897b',
    'Command & Control': '#8e24aa',
}
bar_colors = [tactic_colors.get(t, '#58a6ff') for t in df_results['tactic']]

bars2 = axes[1].barh(df_results['category'], df_results['f1'],
                     color=bar_colors, edgecolor='#30363d',
                     alpha=0.85, height=0.6)
for bar, val in zip(bars2, df_results['f1']):
    axes[1].text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                 f'{val:.3f}', va='center', fontsize=11, color='#e6edf3')

axes[1].set_xlabel('F1 Score', fontsize=12)
axes[1].set_title('F1 Score by Attack Category (coloured by MITRE Tactic)', fontsize=12, color='#3fb950')
axes[1].set_xlim([0, 1.15])
axes[1].grid(True, axis='x')

patches = [mpatches.Patch(color=c, label=t) for t, c in tactic_colors.items()
           if t in df_results['tactic'].values]
axes[1].legend(handles=patches, fontsize=9, loc='lower right')

plt.tight_layout()
plt.savefig('results/per_attack_detection.png', dpi=200, bbox_inches='tight',
            facecolor='#0d1117')
plt.close()
print("   Saved: results/per_attack_detection.png")

# figure 5.8  metric heatmap
print("Generating Figure 5.8: Detection Metrics Heatmap...")

heatmap_data = df_results.set_index('category')[['recall','precision','f1']].sort_values('recall', ascending=False)
heatmap_data.columns = ['Recall', 'Precision', 'F1 Score']

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='RdYlGn',
            vmin=0.5, vmax=1.0, ax=ax,
            linewidths=0.5, linecolor='#30363d',
            annot_kws={'size': 12, 'weight': 'bold'},
            cbar_kws={'label': 'Score'})
ax.set_title('Figure 5.8: Detection Performance Heatmap by Attack Category',
             fontsize=13, color='#e6edf3', pad=12)
ax.set_xlabel('')
ax.set_ylabel('')
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')

plt.tight_layout()
plt.savefig('results/per_attack_heatmap.png', dpi=200, bbox_inches='tight',
            facecolor='#0d1117')
plt.close()
print("   Saved: results/per_attack_heatmap.png")

# table for report
print("\n" + "="*75)
print("TABLE FOR REPORT — Table 5.X: Per-Attack Detection Results")
print("="*75)
print(f"{'Attack Category':<22} {'MITRE Tactic':<20} {'Recall':>8} {'Precision':>10} {'F1':>8}")
print("-"*75)
for _, row in df_results.sort_values('recall', ascending=False).iterrows():
    print(f"  {row['category']:<20} {row['tactic']:<20} "
          f"{row['recall']:>8.3f} {row['precision']:>10.3f} {row['f1']:>8.3f}")
print("="*75)

best  = df_results.loc[df_results['recall'].idxmax()]
worst = df_results.loc[df_results['recall'].idxmin()]

#  report key findings paragraph
print(f"""
   Best detected:  {best['category']} (Recall={best['recall']:.1%})
   Hardest:        {worst['category']} (Recall={worst['recall']:.1%})

""")