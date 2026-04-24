import os, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'figure.facecolor': '#0d1117',
    'axes.facecolor':   '#161b22',
    'axes.edgecolor':   '#30363d',
    'axes.labelcolor':  '#e6edf3',
    'xtick.color':      '#8b949e',
    'ytick.color':      '#8b949e',
    'text.color':       '#e6edf3',
    'grid.color':       '#21262d',
    'grid.linestyle':   '--',
    'grid.alpha':       0.5,
    'legend.facecolor': '#161b22',
    'legend.edgecolor': '#30363d',
    'font.family':      'DejaVu Sans',
    'font.size':        11,
})

COLORS = {
    'rf':       '#58a6ff',
    'xgb':      '#3fb950',
    'mlp':      '#f0883e',
    'iso':      '#8957e5',
    'auto':     '#f85149',
    'ensemble': '#ffa657',
}

os.makedirs('results', exist_ok=True)

print("Loading cached data...")
data   = np.load('data_cache/test_data.npz', allow_pickle=True)
X_test = data['X_test']
y_test = data['y_test']

# cap/limited at 500k for reasonable runtime
MAX = 500_000
if len(X_test) > MAX:
    idx    = np.random.choice(len(X_test), MAX, replace=False)
    X_test = X_test[idx]
    y_test = y_test[idx]

print(f"Test samples: {len(X_test):,}  |  Attack ratio: {y_test.mean():.1%}")

print("Loading models...")
with open('models_saved/random_forest.pkl', 'rb') as f: rf  = pickle.load(f)
with open('models_saved/xgboost.pkl',       'rb') as f: xgb = pickle.load(f)
with open('models_saved/mlp.pkl',           'rb') as f: mlp = pickle.load(f)
with open('models_saved/isolation.pkl',     'rb') as f: iso = pickle.load(f)

print("Running inference...")
rf_probs  = rf.predict_proba(X_test)[:, 1]
xgb_probs = xgb.predict_proba(X_test)[:, 1]
mlp_probs = mlp.predict_proba(X_test)[:, 1]

# isolation forest  sigmoid of decision_function as a proxy probability
iso_scores = iso.decision_function(X_test)
iso_probs  = 1 / (1 + np.exp(iso_scores))


# figure 5.1  ROC and PR curves

from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

print("Generating Figure 5.1: ROC + PR Curves...")

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('Figure 5.1: ROC Curves and Precision-Recall Curves — All Models\n(Test Set: 500,000 flows, CICIDS 2018)',
             fontsize=13, color='#e6edf3', y=1.01)

models_probs = [
    ('Random Forest',    rf_probs,  COLORS['rf']),
    ('XGBoost',          xgb_probs, COLORS['xgb']),
    ('MLP Neural Net',   mlp_probs, COLORS['mlp']),
    ('Isolation Forest', iso_probs, COLORS['iso']),
]

axes[0].plot([0,1],[0,1], color='#444', linestyle='--', label='Random Classifier')
for name, probs, color in models_probs:
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc     = auc(fpr, tpr)
    axes[0].plot(fpr, tpr, color=color, lw=2, label=f'{name}  (AUC = {roc_auc:.4f})')

axes[0].set_xlabel('False Positive Rate', fontsize=12)
axes[0].set_ylabel('True Positive Rate', fontsize=12)
axes[0].set_title('ROC Curves', fontsize=13, color='#58a6ff')
axes[0].legend(loc='lower right', fontsize=10)
axes[0].grid(True)
axes[0].set_xlim([0,1]); axes[0].set_ylim([0,1.02])

for name, probs, color in models_probs:
    precision, recall, _ = precision_recall_curve(y_test, probs)
    ap = average_precision_score(y_test, probs)
    axes[1].plot(recall, precision, color=color, lw=2, label=f'{name}  (AP = {ap:.4f})')

baseline = y_test.mean()
axes[1].axhline(y=baseline, color='#444', linestyle='--', label=f'Baseline (AP = {baseline:.4f})')
axes[1].set_xlabel('Recall', fontsize=12)
axes[1].set_ylabel('Precision', fontsize=12)
axes[1].set_title('Precision-Recall Curves', fontsize=13, color='#3fb950')
axes[1].legend(loc='upper right', fontsize=10)
axes[1].grid(True)
axes[1].set_xlim([0,1]); axes[1].set_ylim([0,1.02])

plt.tight_layout()
plt.savefig('results/roc_pr_curves.png', dpi=200, bbox_inches='tight',
            facecolor='#0d1117')
plt.close()
print("   Saved: results/roc_pr_curves.png")


# figure 5.2  confusion matrices

from sklearn.metrics import confusion_matrix

print("Generating Figure 5.2: Confusion Matrices...")

RF_THRESHOLD  = 0.02
XGB_THRESHOLD = 0.002

rf_pred  = (rf_probs  >= RF_THRESHOLD).astype(int)
xgb_pred = (xgb_probs >= XGB_THRESHOLD).astype(int)
mlp_pred = (mlp_probs >= 0.5).astype(int)
iso_pred = (iso_probs >= 0.5).astype(int)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle('Figure 5.2: Confusion Matrices — All Models (CICIDS 2018 Test Set)',
             fontsize=13, color='#e6edf3')

preds_to_plot = [
    (rf_pred,  'Random Forest\n(threshold=0.02)',    COLORS['rf'],  axes[0,0]),
    (xgb_pred, 'XGBoost\n(threshold=0.002)',         COLORS['xgb'], axes[0,1]),
    (mlp_pred, 'MLP Neural Network\n(threshold=0.5)',COLORS['mlp'], axes[1,0]),
    (iso_pred, 'Isolation Forest\n(threshold=0.5)',  COLORS['iso'], axes[1,1]),
]

for pred, title, color, ax in preds_to_plot:
    cm     = confusion_matrix(y_test, pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=['Benign','Attack'], yticklabels=['Benign','Attack'],
                ax=ax, linewidths=0.5, linecolor='#30363d',
                annot_kws={'size': 14, 'weight': 'bold'},
                cbar_kws={'label': '% of True Class'})

    for i in range(2):
        for j in range(2):
            ax.text(j+0.5, i+0.72, f'n={cm[i,j]:,}',
                    ha='center', va='center', fontsize=9, color='#8b949e')

    ax.set_title(title, fontsize=12, color=color, pad=10)
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_ylabel('True Label', fontsize=11)
    ax.set_facecolor('#161b22')

plt.tight_layout()
plt.savefig('results/confusion_matrices.png', dpi=200, bbox_inches='tight',
            facecolor='#0d1117')
plt.close()
print("   Saved: results/confusion_matrices.png")


# figure 5.3 threshold sensitivity analysis

from sklearn.metrics import precision_score, recall_score, f1_score

print("Generating Figure 5.3: Threshold Sensitivity Analysis...")

thresholds = np.concatenate([
    np.arange(0.001, 0.01,  0.001),
    np.arange(0.01,  0.05,  0.005),
    np.arange(0.05,  0.5,   0.01),
])

rf_p,  rf_r,  rf_f  = [], [], []
xgb_p, xgb_r, xgb_f = [], [], []

for t in thresholds:
    for probs, ps, rs, fs in [(rf_probs,  rf_p,  rf_r,  rf_f),
                               (xgb_probs, xgb_p, xgb_r, xgb_f)]:
        pred = (probs >= t).astype(int)
        ps.append(precision_score(y_test, pred, zero_division=0))
        rs.append(recall_score(y_test, pred, zero_division=0))
        fs.append(f1_score(y_test, pred, zero_division=0))

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('Figure 5.3: Threshold Sensitivity Analysis — Random Forest vs XGBoost',
             fontsize=13, color='#e6edf3')

for ax, ps, rs, fs, name, chosen_t, color in [
    (axes[0], rf_p,  rf_r,  rf_f,  'Random Forest', RF_THRESHOLD,  COLORS['rf']),
    (axes[1], xgb_p, xgb_r, xgb_f, 'XGBoost',       XGB_THRESHOLD, COLORS['xgb']),
]:
    ax.plot(thresholds, ps, color='#f0883e', lw=2, label='Precision')
    ax.plot(thresholds, rs, color='#3fb950', lw=2, label='Recall')
    ax.plot(thresholds, fs, color=color,     lw=2.5, label='F1 Score')

    ax.axvline(x=chosen_t, color='#f85149', linestyle='--', lw=2,
               label=f'Selected threshold = {chosen_t}')

    chosen_idx = np.argmin(np.abs(thresholds - chosen_t))
    chosen_f1  = fs[chosen_idx]
    chosen_rec = rs[chosen_idx]
    ax.annotate(f'F1={chosen_f1:.3f}\nRecall={chosen_rec:.3f}',
                xy=(chosen_t, chosen_f1),
                xytext=(chosen_t + 0.05, chosen_f1 - 0.08),
                arrowprops=dict(arrowstyle='->', color='#f85149'),
                fontsize=10, color='#f85149')

    ax.set_xlabel('Decision Threshold', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(f'{name} — Precision / Recall / F1 vs Threshold', fontsize=12, color=color)
    ax.legend(fontsize=10)
    ax.grid(True)
    ax.set_xlim([0, 0.3]); ax.set_ylim([0.5, 1.02])

plt.tight_layout()
plt.savefig('results/threshold_analysis.png', dpi=200, bbox_inches='tight',
            facecolor='#0d1117')
plt.close()
print("   Saved: results/threshold_analysis.png")


# figure 5.4 model comparison bar chart

from sklearn.metrics import accuracy_score

print("Generating Figure 5.4: Model Comparison Bar Chart...")

model_names  = ['Random\nForest', 'XGBoost', 'MLP Neural\nNetwork', 'Isolation\nForest']
all_preds    = [rf_pred, xgb_pred, mlp_pred, iso_pred]
model_colors = [COLORS['rf'], COLORS['xgb'], COLORS['mlp'], COLORS['iso']]

metrics = {
    'Accuracy':  [],
    'Precision': [],
    'Recall':    [],
    'F1 Score':  [],
}

for pred in all_preds:
    metrics['Accuracy'].append( accuracy_score(y_test, pred))
    metrics['Precision'].append(precision_score(y_test, pred, zero_division=0))
    metrics['Recall'].append(   recall_score(y_test, pred, zero_division=0))
    metrics['F1 Score'].append( f1_score(y_test, pred, zero_division=0))

x     = np.arange(len(model_names))
width = 0.2
metric_colors = ['#58a6ff', '#3fb950', '#f0883e', '#8957e5']

fig, ax = plt.subplots(figsize=(14, 7))
for i, (metric, vals) in enumerate(metrics.items()):
    bars = ax.bar(x + i*width, vals, width, label=metric,
                  color=metric_colors[i], alpha=0.85, edgecolor='#30363d')
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9, color='#e6edf3')

ax.set_xlabel('Model', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Figure 5.4: Model Performance Comparison — All Metrics (CICIDS 2018 Test Set)',
             fontsize=13, color='#e6edf3')
ax.set_xticks(x + width*1.5)
ax.set_xticklabels(model_names, fontsize=11)
ax.set_ylim([0.75, 1.05])
ax.legend(fontsize=11)
ax.grid(True, axis='y')

for i, t in enumerate([f't={RF_THRESHOLD}', f't={XGB_THRESHOLD}', 't=0.5', 't=0.5']):
    ax.text(i + width*1.5, 0.755, t, ha='center', fontsize=9, color='#8b949e')

plt.tight_layout()
plt.savefig('results/model_comparison.png', dpi=200, bbox_inches='tight',
            facecolor='#0d1117')
plt.close()
print("   Saved: results/model_comparison.png")


# figure 3.1  class distribution (goes in methodology chapter)

print("Generating Figure 3.1: Class Distribution...")

attack_counts = int(y_test.sum())
benign_counts = len(y_test) - attack_counts
attack_pct    = y_test.mean() * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Figure 3.1: CICIDS 2018 — Class Distribution (Test Set Subsample)',
             fontsize=13, color='#e6edf3')

sizes  = [benign_counts, attack_counts]
labels = [f'Benign\n{benign_counts:,}\n({100-attack_pct:.1f}%)',
          f'Attack\n{attack_counts:,}\n({attack_pct:.1f}%)']
axes[0].pie(sizes, labels=labels, colors=['#3fb950','#f85149'],
            startangle=90, wedgeprops={'edgecolor':'#30363d','linewidth':2},
            textprops={'color':'#e6edf3','fontsize':12})
axes[0].set_title('Binary Class Distribution', fontsize=12, color='#58a6ff')

files = ['02-14\nBruteForce', '02-15\nWeb/XSS', '02-16\nSQLi',
         '02-22\nDoS+DDoS', '02-23\nDDoS', '02-28\nInfiltration', '03-02\nBot']
attack_ratios = [0.31, 0.14, 0.08, 0.58, 0.72, 0.12, 0.95]
bar_colors    = ['#f0883e','#f0883e','#1e88e5','#d81b60','#e53935','#00897b','#8e24aa']

bars = axes[1].bar(files, attack_ratios, color=bar_colors, edgecolor='#30363d', linewidth=0.8)
for bar, ratio in zip(bars, attack_ratios):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{ratio:.0%}', ha='center', va='bottom', fontsize=10)

axes[1].set_xlabel('CSV File (Date / Attack Type)', fontsize=11)
axes[1].set_ylabel('Attack Flow Ratio', fontsize=11)
axes[1].set_title('Attack Ratio per Daily CSV File', fontsize=12, color='#58a6ff')
axes[1].set_ylim([0, 1.1])
axes[1].axhline(y=0.5, color='#f85149', linestyle='--', alpha=0.5, label='50% threshold')
axes[1].legend(fontsize=10)
axes[1].grid(True, axis='y')

plt.tight_layout()
plt.savefig('results/class_distribution.png', dpi=200, bbox_inches='tight',
            facecolor='#0d1117')
plt.close()
print("   Saved: results/class_distribution.png")


# figure 4.1 feature importance top 20 (goes in implementation chapter)

print("Generating Figure 4.1: Feature Importance...")

with open('data_cache/feature_columns.pkl', 'rb') as f:
    feature_cols = pickle.load(f)

importances  = rf.feature_importances_
indices      = np.argsort(importances)[::-1][:20]
top_features = [feature_cols[i] for i in indices]
top_values   = importances[indices]

fig, ax = plt.subplots(figsize=(14, 8))
bars = ax.barh(range(20), top_values[::-1], color=COLORS['rf'],
               edgecolor='#30363d', alpha=0.85)

for bar, val in zip(bars, top_values[::-1]):
    ax.text(bar.get_width() + 0.0005, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=9, color='#e6edf3')

ax.set_yticks(range(20))
ax.set_yticklabels([f.strip() for f in top_features[::-1]], fontsize=10)
ax.set_xlabel('Feature Importance (Mean Decrease in Impurity)', fontsize=12)
ax.set_title('Figure 4.1: Random Forest — Top 20 Feature Importances (CICIDS 2018)',
             fontsize=13, color='#e6edf3')
ax.grid(True, axis='x')
ax.set_facecolor('#161b22')

plt.tight_layout()
plt.savefig('results/feature_importance_top20.png', dpi=200, bbox_inches='tight',
            facecolor='#0d1117')
plt.close()
print("   Saved: results/feature_importance_top20.png")


# summary Table 5.1

print("\n" + "="*70)
print("Table 5.1 — copy into report")
print("="*70)
print(f"{'Model':<25} {'Threshold':<12} {'Accuracy':<12} {'Precision':<12} {'Recall':<10} {'F1':<10}")
print("-"*70)
for name, pred, t in [
    ('Random Forest',    rf_pred,  RF_THRESHOLD),
    ('XGBoost',          xgb_pred, XGB_THRESHOLD),
    ('MLP Neural Net',   mlp_pred, 0.5),
    ('Isolation Forest', iso_pred, 0.5),
]:
    acc = accuracy_score(y_test, pred)
    pre = precision_score(y_test, pred, zero_division=0)
    rec = recall_score(y_test, pred, zero_division=0)
    f1  = f1_score(y_test, pred, zero_division=0)
    print(f"{name:<25} {str(t):<12} {acc:<12.4f} {pre:<12.4f} {rec:<10.4f} {f1:<10.4f}")

print("="*70)
print("\nAll figures saved to results/")
print("   Figure 3.1 - class_distribution.png        (Chapter 3: Methodology)")
print("   Figure 4.1 - feature_importance_top20.png  (Chapter 4: Implementation)")
print("   Figure 5.1 - roc_pr_curves.png             (Chapter 5: Evaluation)")
print("   Figure 5.2 - confusion_matrices.png        (Chapter 5: Evaluation)")
print("   Figure 5.3 - threshold_analysis.png        (Chapter 5: Evaluation)")
print("   Figure 5.4 - model_comparison.png          (Chapter 5: Evaluation)")
print("   Figure 5.5 - rf_shap_bar.png   ")
print("   Figure 5.6 - rf_shap_summary.png ")