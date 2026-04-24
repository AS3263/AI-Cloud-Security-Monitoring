import logging
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR  = os.path.join(BASE_DIR, "logs")

os.makedirs(LOG_DIR, exist_ok=True)
#logging to Security LOG
LOG_FILE = os.path.join(LOG_DIR, "security.log")

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


def log_event(prediction: str, score: float, severity: str,
              attack_types: dict = None) -> None:
    if attack_types:
        type_str = ";".join(
            f"{k.strip()}={v}" for k, v in attack_types.items() if v > 0
        )
    else:
        type_str = "None"

    logging.info(
        f"Prediction={prediction} | "
        f"Score={score:.6f} | "
        f"Severity={severity.strip()} | "
        f"AttackTypes={type_str}"
    )