import os, pickle, time, warnings
import numpy as np
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'figure.facecolor': '#0d1117', 'axes.facecolor': '#161b22',
    'axes.edgecolor': '#30363d', 'axes.labelcolor': '#e6edf3',
    'xtick.color': '#8b949e', 'ytick.color': '#8b949e',
    'text.color': '#e6edf3', 'grid.color': '#21262d',
    'grid.alpha': 0.5, 'legend.facecolor': '#161b22',
    'font.size': 11,
})

os.makedirs('results', exist_ok=True)

print("Loading data and models...")
train = np.load('data_cache/train_data.npz', allow_pickle=True)
test  = np.load('data_cache/test_data.npz',  allow_pickle=True)

X_train_full = train['X_train'];  y_train_full = train['y_train']
X_test_full  = test['X_test'];    y_test_full  = test['y_test']

# subsample to keep things fast
rng = np.random.RandomState(42)
idx_tr = rng.choice(len(X_train_full), min(200_000, len(X_train_full)), replace=False)
idx_te = rng.choice(len(X_test_full),  min(100_000, len(X_test_full)),  replace=False)
X_tr = X_train_full[idx_tr];  y_tr = y_train_full[idx_tr]
X_te = X_test_full[idx_te];   y_te = y_test_full[idx_te]

with open('models_saved/random_forest.pkl', 'rb') as f: rf  = pickle.load(f)
with open('models_saved/xgboost.pkl',       'rb') as f: xgb = pickle.load(f)
with open('models_saved/mlp.pkl',           'rb') as f: mlp = pickle.load(f)
with open('models_saved/isolation.pkl',     'rb') as f: iso = pickle.load(f)

print(f"  Train: {len(X_tr):,} | Test: {len(X_te):,}")


# 1. CROSS-VALIDATION
print("\n" + "="*55)
print("1. 5-FOLD STRATIFIED CROSS-VALIDATION")
print("="*55)

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score, make_scorer

f1_scorer = make_scorer(f1_score, zero_division=0)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 50k for  much faster
cv_size = min(50_000, len(X_tr))
idx_cv  = rng.choice(len(X_tr), cv_size, replace=False)
X_cv = X_tr[idx_cv]; y_cv = y_tr[idx_cv]

print(f"   Running on {cv_size:,} samples (5 folds)...")

cv_scores = cross_val_score(rf, X_cv, y_cv, cv=cv,
                            scoring=f1_scorer, n_jobs=-1, verbose=0)

print(f"\n   Fold scores: {[f'{s:.4f}' for s in cv_scores]}")
print(f"   Mean F1:     {cv_scores.mean():.4f}")
print(f"   Std Dev:     {cv_scores.std():.4f}")
print(f"   95% CI:      [{cv_scores.mean()-2*cv_scores.std():.4f}, "
      f"{cv_scores.mean()+2*cv_scores.std():.4f}]")


# 2. CALIBRATED ENSEMBLE V2
print("="*55)
print("2. CALIBRATED ENSEMBLE V2")
print("="*55)

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

# MLP probabilities are on a different scale to RF — isotonic regression fixes that
print("   Calibrating MLP (isotonic)...")
mlp_calibrated = CalibratedClassifierCV(mlp, method='isotonic', cv=3)
mlp_calibrated.fit(X_tr, y_tr)

# calibrate XGB too for consistency
xgb_calibrated = CalibratedClassifierCV(xgb, method='isotonic', cv=3)
xgb_calibrated.fit(X_tr, y_tr)

ensemble_v2 = VotingClassifier(
    estimators=[
        ('rf',  rf),
        ('xgb', xgb_calibrated),
        ('mlp', mlp_calibrated),
    ],
    voting='soft',
    weights=[3, 2, 1],
    n_jobs=-1
)
print("   Fitting calibrated ensemble...")
ensemble_v2.fit(X_tr, y_tr)

probs_v2 = ensemble_v2.predict_proba(X_te)[:, 1]
preds_v2 = (probs_v2 >= 0.02).astype(int)

acc = accuracy_score(y_te, preds_v2)
pre = precision_score(y_te, preds_v2, zero_division=0)
rec = recall_score(y_te, preds_v2, zero_division=0)
f1  = f1_score(y_te, preds_v2, zero_division=0)

print(f"\n   Results at threshold=0.02:")
print(f"   Accuracy:  {acc:.4f}")
print(f"   Precision: {pre:.4f}")
print(f"   Recall:    {rec:.4f}")
print(f"   F1 Score:  {f1:.4f}")

improvement = f1 - 0.7227
print(f"\n   Old ensemble: F1=0.7227  Recall=0.6443")
print(f"   New ensemble: F1={f1:.4f}  Recall={rec:.4f}  (+{improvement:.4f})")

with open('models_saved/ensemble_calibrated.pkl', 'wb') as f:
    pickle.dump(ensemble_v2, f, protocol=4)
print(f"   Saved: models_saved/ensemble_calibrated.pkl")


# 3. LEARNING CURVE
print("="*55)
print("3. LEARNING CURVE")
print("="*55)

from sklearn.model_selection import learning_curve

train_sizes, train_scores, val_scores = learning_curve(
    rf, X_cv, y_cv,
    train_sizes=np.linspace(0.1, 1.0, 8),
    cv=3, scoring=f1_scorer,
    n_jobs=-1, verbose=0
)

train_mean = train_scores.mean(axis=1)
train_std  = train_scores.std(axis=1)
val_mean   = val_scores.mean(axis=1)
val_std    = val_scores.std(axis=1)

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(train_sizes, train_mean, 'o-', color='#58a6ff', lw=2, label='Training F1')
ax.fill_between(train_sizes, train_mean-train_std, train_mean+train_std,
                alpha=0.2, color='#58a6ff')
ax.plot(train_sizes, val_mean, 's-', color='#3fb950', lw=2, label='Validation F1 (3-fold CV)')
ax.fill_between(train_sizes, val_mean-val_std, val_mean+val_std,
                alpha=0.2, color='#3fb950')

ax.set_xlabel('Training Set Size (samples)', fontsize=12)
ax.set_ylabel('F1 Score', fontsize=12)
ax.set_title('Figure 5.9: Random Forest Learning Curve - F1 vs Training Data Size',
             fontsize=13, color='#e6edf3')
ax.legend(fontsize=11)
ax.grid(True)
ax.set_ylim([0.7, 1.05])

conv_idx = np.where(val_mean >= val_mean.max() - 0.005)[0][0]
ax.axvline(x=train_sizes[conv_idx], color='#f85149', linestyle='--', alpha=0.7,
           label=f'Convergence (~{train_sizes[conv_idx]:,.0f} samples)')
ax.legend(fontsize=11)

plt.tight_layout()
plt.savefig('results/learning_curve.png', dpi=200, bbox_inches='tight',
            facecolor='#0d1117')
plt.close()
print("   Saved: results/learning_curve.png")


# 4. INFERENCE SPEED BENCHMARK
print("="*55)
print("4. INFERENCE SPEED BENCHMARK")
print("="*55)

BATCH_SIZE = 1000
N_RUNS     = 10
X_bench    = X_te[:BATCH_SIZE]

benchmarks = {}

models_to_bench = {
    'Random Forest':    (rf,  'predict_proba'),
    'XGBoost':          (xgb, 'predict_proba'),
    'MLP Neural Net':   (mlp, 'predict_proba'),
    'Isolation Forest': (iso, 'decision_function'),
    'Ensemble v2':      (ensemble_v2, 'predict_proba'),
}

print(f"\n   {N_RUNS} runs x {BATCH_SIZE} flows:\n")
print(f"   {'Model':<22} {'Mean (ms)':>10} {'Std (ms)':>10} {'Flows/sec':>12} {'<300ms?':>10}")
print("   " + "-"*66)

for name, (model, method) in models_to_bench.items():
    times = []
    func = getattr(model, method)
    func(X_bench)  # warmup run
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        func(X_bench)
        times.append((time.perf_counter() - t0) * 1000)

    mean_ms = np.mean(times)
    std_ms  = np.std(times)
    fps     = BATCH_SIZE / (mean_ms / 1000)
    rt_ok   = "yes" if mean_ms < 300 else "marginal"

    benchmarks[name] = {'mean': mean_ms, 'std': std_ms, 'fps': fps}
    print(f"   {name:<22} {mean_ms:>10.1f} {std_ms:>10.1f} {fps:>12,.0f} {rt_ok:>10}")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Figure 5.10: Inference Latency Benchmark (1,000 flows per batch)',
             fontsize=13, color='#e6edf3')

colors = ['#58a6ff','#3fb950','#f0883e','#8957e5','#ffa657']
names  = list(benchmarks.keys())
means  = [benchmarks[n]['mean'] for n in names]
stds   = [benchmarks[n]['std']  for n in names]
fps    = [benchmarks[n]['fps']  for n in names]

bars = axes[0].bar(names, means, color=colors, edgecolor='#30363d',
                   alpha=0.85, yerr=stds, capsize=5,
                   error_kw={'ecolor':'#8b949e','elinewidth':1.5})
axes[0].axhline(y=300, color='#f85149', linestyle='--', lw=2, label='300ms real-time limit')
for bar, val in zip(bars, means):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
                 f'{val:.0f}ms', ha='center', fontsize=10, color='#e6edf3')
axes[0].set_ylabel('Mean Inference Time (ms)', fontsize=12)
axes[0].set_title('Latency per 1,000 Flows', fontsize=12, color='#58a6ff')
axes[0].set_xticklabels(names, rotation=15, ha='right', fontsize=10)
axes[0].legend(fontsize=10); axes[0].grid(True, axis='y')

bars2 = axes[1].bar(names, fps, color=colors, edgecolor='#30363d', alpha=0.85)
for bar, val in zip(bars2, fps):
    axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+200,
                 f'{val:,.0f}', ha='center', fontsize=10, color='#e6edf3')
axes[1].set_ylabel('Throughput (Flows per Second)', fontsize=12)
axes[1].set_title('Throughput Comparison', fontsize=12, color='#3fb950')
axes[1].set_xticklabels(names, rotation=15, ha='right', fontsize=10)
axes[1].grid(True, axis='y')

plt.tight_layout()
plt.savefig('results/inference_speed.png', dpi=200, bbox_inches='tight',
            facecolor='#0d1117')
plt.close()
print("\n   Saved: results/inference_speed.png")

print("\n" + "="*55)
print("Done. Output files:")
print("="*55)
print("  results/learning_curve.png        -> Figure 5.9")
print("  results/inference_speed.png       -> Figure 5.10")
print("  models_saved/ensemble_calibrated.pkl")
print()
print("  Key numbers:")
print(f"  CV F1: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
print(f"  Calibrated Ensemble F1: {f1:.4f}")
print(f"  Fastest model: {min(benchmarks, key=lambda k: benchmarks[k]['mean'])}")
print(f"  All under 300ms: "
      f"{'yes' if all(v['mean'] < 300 for v in benchmarks.values()) else 'check above'}")