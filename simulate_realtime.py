import numpy as np
import time
import os
from logger import log_event


# number of features must match scaler.n_features_in_
N_FEATURES = 78

# synthetic attack scenarios  derived from CICIDS 2018 training distribution
# label_name, mean_shift, noise_scale, attack_frac
ATTACK_SCENARIOS = [
    ("DDoS attacks-LOIC-HTTP",   2.5,  0.8,  0.85),
    ("DDOS attack-LOIC-UDP",     2.2,  0.9,  0.80),
    ("DDOS attack-HOIC",         2.3,  0.8,  0.82),
    ("DoS attacks-SlowHTTPTest", 1.8,  1.0,  0.65),
    ("DoS attacks-Hulk",         2.0,  0.9,  0.70),
    ("DoS attacks-GoldenEye",    1.9,  0.9,  0.68),
    ("FTP-BruteForce",           1.5,  1.1,  0.50),
    ("SSH-Bruteforce",           1.6,  1.0,  0.55),
    ("Brute Force -Web",         1.4,  1.1,  0.45),
    ("Brute Force -XSS",         1.3,  1.2,  0.40),
    ("SQL Injection",            1.5,  1.0,  0.45),
    ("Infilteration",            1.2,  1.3,  0.30),
    ("Bot",                      1.4,  1.1,  0.38),
]


def _gen_benign_batch(n: int, n_features: int, rng: np.random.Generator) -> np.ndarray:
    #Benign-like scaled vectors — cluster near zero
    return rng.normal(loc=0.0, scale=1.0, size=(n, n_features)).astype(np.float32)


def _gen_attack_batch(
    n: int,
    n_features: int,
    mean_shift: float,
    noise_scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    #Attack-like scaled vectors  shifted mean to separate from benign
    shifts = rng.normal(loc=mean_shift, scale=0.3, size=n_features)
    X = rng.normal(loc=shifts, scale=noise_scale, size=(n, n_features))
    return X.astype(np.float32)


def _build_mixed_batch(
    n: int,
    attack_frac: float,
    scenario: tuple,
    n_features: int,
    rng: np.random.Generator,
) -> tuple:
    import pandas as pd

    label_name, mean_shift, noise_scale, _ = scenario
    n_attack = int(n * attack_frac)
    n_benign = n - n_attack

    X_parts = []
    labels  = []

    if n_benign > 0:
        X_parts.append(_gen_benign_batch(n_benign, n_features, rng))
        labels.extend(["Benign"] * n_benign)

    if n_attack > 0:
        X_parts.append(_gen_attack_batch(n_attack, n_features, mean_shift, noise_scale, rng))
        labels.extend([label_name] * n_attack)

    X   = np.vstack(X_parts)
    idx = rng.permutation(len(labels))
    X   = X[idx]
    labels = [labels[i] for i in idx]

    return X, pd.Series(labels)


def get_severity(attack_ratio: float) -> str:
    if attack_ratio == 0:       return "NORMAL"
    elif attack_ratio < 0.10:   return "LOW"
    elif attack_ratio < 0.30:   return "MEDIUM"
    elif attack_ratio < 0.60:   return "HIGH"
    else:                       return "CRITICAL"


# demo scenario schedule
# description, n_batches, attack_frac, scenario_index or None for pure benign
DEMO_SCHEDULE = [
    ("BENIGN BASELINE",     20, 0.00, None),
    ("DoS/DDoS RAMP",       15, 0.72, 0),
    ("DoS/DDoS RAMP",       10, 0.83, 1),
    ("BRUTE-FORCE SURGE",   12, 0.52, 6),
    ("BRUTE-FORCE SURGE",   10, 0.58, 7),
    ("WEB ATTACKS",         10, 0.44, 8),
    ("SQL INJECTION",        8, 0.46, 10),
    ("BOT ACTIVITY",        10, 0.40, 12),
    ("INFILTRATION",         8, 0.32, 11),
    ("COOL DOWN",           15, 0.05, 3),
    ("RETURNING TO NORMAL", 20, 0.00, None),
]


def run_synthetic_monitoring(
    model,
    scaler,
    batch_size: int = 500,
    threshold: float = 0.02,
    batch_delay: float = 0.4,
    loop: bool = True,
) -> None:

    import pandas as pd

    n_features = scaler.n_features_in_
    rng = np.random.default_rng(seed=None)

    os.makedirs("logs", exist_ok=True)

    print("\n" + "=" * 60)
    print("Synthetic simulation started")
    print(f"   Features:  {n_features}")
    print(f"   Batch:     {batch_size} flows/batch")
    print(f"   Threshold: {threshold}")
    print(f"   Looping:   {loop}")
    print("=" * 60)
    print("\n   No dataset found — using synthetic traffic generator.")
    print("   Dashboard behaviour is identical to real-data mode.\n")

    cycle         = 0
    total_batches = 0
    total_attacks = 0
    total_flows   = 0

    while True:
        cycle += 1
        print(f"\n{'─'*60}")
        print(f"  Simulation cycle {cycle}")
        print(f"{'─'*60}")

        for phase_name, n_batches, attack_frac, scenario_idx in DEMO_SCHEDULE:

            scenario   = ATTACK_SCENARIOS[scenario_idx] if scenario_idx is not None else None
            label_name = scenario[0] if scenario else "Benign"

            print(f"\n  Phase: {phase_name}  "
                  f"({n_batches} batches, {attack_frac*100:.0f}% attack, "
                  f"type={label_name})")

            for _ in range(n_batches):
                total_batches += 1

                if scenario is None or attack_frac == 0:
                    X_raw         = _gen_benign_batch(batch_size, n_features, rng)
                    labels_series = pd.Series(["Benign"] * batch_size)
                else:
                    X_raw, labels_series = _build_mixed_batch(
                        batch_size, attack_frac, scenario, n_features, rng
                    )

                # vectors are already in scaled space transform anyway to keep the pipeline consistent with real-data mode

                try:
                    X_scaled = scaler.transform(X_raw)
                except Exception:
                    X_scaled = X_raw

                try:
                    probs = model.predict_proba(X_scaled)[:, 1]
                except Exception as e:
                    print(f"    predict error: {e}")
                    probs = np.zeros(len(X_scaled))

                preds        = (probs >= threshold).astype(int)
                attack_count = int(np.sum(preds))
                attack_ratio = attack_count / len(preds)
                severity     = get_severity(attack_ratio)

                total_attacks += attack_count
                total_flows   += len(preds)

                attack_types: dict = {}
                if attack_count > 0:
                    attack_mask   = preds.astype(bool)
                    attack_labels = labels_series.iloc[:len(preds)][attack_mask]
                    attack_labels = attack_labels[
                        ~attack_labels.str.lower().isin(["benign", ""])
                    ]
                    if len(attack_labels) > 0:
                        attack_types = attack_labels.value_counts().to_dict()

                type_summary = (
                    ", ".join(f"{k}:{v}" for k, v in list(attack_types.items())[:3])
                    if attack_types else "no attacks detected"
                )
                print(
                    f"    [{severity:8s}] batch {total_batches:>5} -> "
                    f"{attack_count:>4}/{len(preds)} malicious "
                    f"({attack_ratio*100:5.1f}%)  [{type_summary}]"
                )

                log_event(
                    prediction="Batch Alert" if attack_count > 0 else "Normal",
                    score=attack_ratio,
                    severity=severity,
                    attack_types=attack_types if attack_types else None,
                )

                time.sleep(batch_delay)

        if not loop:
            break

    print("\n" + "=" * 60)
    print("Synthetic simulation completed")
    print(f"  Cycles:   {cycle}")
    print(f"  Batches:  {total_batches}")
    print(f"  Flows:    {total_flows:,}")
    print(f"  Attacks:  {total_attacks:,}")
    avg = total_attacks / total_flows * 100 if total_flows else 0
    print(f"  Attack %: {avg:.2f}%")
    print("=" * 60)