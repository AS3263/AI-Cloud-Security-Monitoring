import pandas as pd
import numpy as np
import time
import os
from logger import log_event


# which attacks live in each CICIDS 2018 file  used for console labels only
FILE_ATTACK_HINT = {
    "02-14-2018.csv": "FTP-BruteForce / SSH-Bruteforce",
    "02-15-2018.csv": "Brute Force -Web / Brute Force -XSS",
    "02-16-2018.csv": "SQL Injection",
    "02-20-2018.csv": "DoS attacks (SlowLoris / Hulk / GoldenEye)",
    "02-21-2018.csv": "DoS attacks (Slowhttptest / Hulk / GoldenEye)",
    "02-22-2018.csv": "DoS + DDoS attacks-LOIC-HTTP",
    "02-23-2018.csv": "DDoS attacks-LOIC-UDP / HOIC",
    "02-28-2018.csv": "Infiltration",
    "03-01-2018.csv": "Bot",
    "03-02-2018.csv": "Bot",
}


def get_severity(mean_prob: float) -> str:
    if mean_prob < 0.05:
        return "NORMAL"
    elif mean_prob < 0.25:
        return "LOW"
    elif mean_prob < 0.45:
        return "MEDIUM"
    elif mean_prob < 0.65:
        return "HIGH"
    else:
        return "CRITICAL"


def _process_file(
    file_path: str,
    model,
    scaler,
    feature_columns,
    batch_size: int,
    threshold: float,
    counters: dict,
    severity_rank: dict,
) -> None:


    fname = os.path.basename(file_path)
    hint  = FILE_ATTACK_HINT.get(fname, "Unknown")
    print(f"\n{fname}  [{hint}]")
    print("-" * 60)


    try:
        df_full = pd.read_csv(file_path, low_memory=False)
    except Exception as e:
        print(f"  Error reading {file_path}: {e}")
        return

    df_full.columns = df_full.columns.str.strip()

    # Save labels before any dropping
    if "Label" in df_full.columns:
        all_labels = df_full["Label"].str.strip().reset_index(drop=True)
    else:
        all_labels = pd.Series(["Unknown"] * len(df_full))

    drop_cols = ["Label", "Timestamp", "Flow ID",
                 "Src IP", "Dst IP", "Src Port", "Dst Port", "Protocol"]
    df_full = df_full.drop(columns=drop_cols, errors="ignore")

    for col in df_full.columns:
        df_full[col] = pd.to_numeric(df_full[col], errors="coerce")

    df_full = df_full.reindex(columns=feature_columns, fill_value=0)
    df_full.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_full.fillna(0, inplace=True)

    total_rows = len(df_full)

    for start in range(0, total_rows, batch_size):
        chunk      = df_full.iloc[start:start + batch_size]
        labels_raw = all_labels.iloc[start:start + batch_size].reset_index(drop=True)

        counters["batches"] += 1

        if len(chunk) == 0:
            continue

        X_chunk = scaler.transform(chunk)
        probs   = model.predict_proba(X_chunk)[:, 1]
        preds   = (probs >= threshold).astype(int)

        attack_count = int(np.sum(preds))
        counters["attacks"] += attack_count
        counters["flows"]   += len(chunk)

        attack_ratio = attack_count / len(chunk)

        # Use mean_prob (NOT attack ratio) for both severity and the logged score.
        # attack_ratio is ~1.0 for every attack batch - flat chart + same severity.
        # mean_prob varies naturally per batch - wavy score chart + real severity spread.
        mean_prob = float(np.mean(probs))
        severity  = get_severity(mean_prob)

        if severity_rank[severity] > severity_rank[counters["highest_severity"]]:
            counters["highest_severity"] = severity

        # Attack type resolution 3-tier priority
        attack_types: dict = {}
        if attack_count > 0:
            attack_mask   = preds.astype(bool)
            attack_labels = labels_raw.iloc[:len(preds)][attack_mask]


            attack_labels_clean = attack_labels[
                ~attack_labels.str.lower().isin(["benign", "", "label"])
            ]

            if len(attack_labels_clean) > 0:
                attack_types = attack_labels_clean.value_counts().to_dict()
            else:
                hint_label   = FILE_ATTACK_HINT.get(fname, "Suspicious Activity")
                attack_types = {hint_label: attack_count}

        type_summary = (
            ", ".join(f"{k}:{v}" for k, v in list(attack_types.items())[:3])
            if attack_types
            else "benign traffic"
        )
        print(
            f"  [{severity:8s}] batch {counters['batches']:>5} -> "
            f"{attack_count:>5}/{len(chunk)} malicious "
            f"({attack_ratio * 100:5.1f}%)  score={mean_prob:.4f}  [{type_summary}]"
        )

        log_event(
            prediction="Batch Alert" if attack_count > 0 else "Normal",
            score=mean_prob,
            severity=severity,
            attack_types=attack_types if attack_types else None,
        )

        time.sleep(0.05)


def run_realtime_monitoring(
    model,
    scaler,
    feature_columns,
    file_paths,
    batch_size: int = 1000,
    threshold:  float = 0.02,
) -> None:


    if isinstance(file_paths, str):
        file_paths = [file_paths]

    print("\n" + "=" * 60)
    print("Real-time monitoring started")
    print(f"   Files:     {len(file_paths)}")
    print(f"   Threshold: {threshold}")
    print("=" * 60)

    os.makedirs("logs", exist_ok=True)

    severity_rank = {
        "NORMAL": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4
    }
    counters = {
        "batches":          0,
        "attacks":          0,
        "flows":            0,
        "highest_severity": "NORMAL",
    }

    start_time = time.time()

    for fp in file_paths:
        if not os.path.exists(fp):
            print(f"  Skipping (not found): {fp}")
            continue
        _process_file(
            fp, model, scaler, feature_columns,
            batch_size, threshold, counters, severity_rank,
        )

    elapsed         = time.time() - start_time
    avg_attack_rate = (
        counters["attacks"] / counters["flows"] * 100
        if counters["flows"] > 0 else 0
    )
    avg_batch_time = elapsed / counters["batches"] if counters["batches"] > 0 else 0

    print("\n" + "=" * 60)
    print("Monitoring summary")
    print("=" * 60)
    print(f"  Total batches:    {counters['batches']}")
    print(f"  Total flows:      {counters['flows']}")
    print(f"  Total attacks:    {counters['attacks']}")
    print(f"  Avg attack rate:  {avg_attack_rate:.2f}%")
    print(f"  Highest severity: {counters['highest_severity']}")
    print(f"  Avg time/batch:   {avg_batch_time:.4f}s")
    print("\n  Real-time monitoring completed.")