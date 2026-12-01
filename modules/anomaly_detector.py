"""
modules/anomaly_detector.py
Isolation Forest anomaly detection with normalised score output.
"""

import numpy as np
import joblib
from sklearn.ensemble import IsolationForest
from config import (
    ISO_FOREST_PATH, IF_CONTAMINATION, IF_N_ESTIMATORS,
    IF_MAX_SAMPLES, RANDOM_SEED,
)


# ── Training ───────────────────────────────────────────────────────────────

def train_isolation_forest(X: np.ndarray) -> IsolationForest:
    """Fit Isolation Forest and persist model."""
    clf = IsolationForest(
        n_estimators=IF_N_ESTIMATORS,
        contamination=IF_CONTAMINATION,
        max_samples=IF_MAX_SAMPLES,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    clf.fit(X)
    ISO_FOREST_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, ISO_FOREST_PATH)
    return clf


# ── Inference ──────────────────────────────────────────────────────────────

def load_isolation_forest() -> IsolationForest:
    return joblib.load(ISO_FOREST_PATH)


def get_anomaly_score(clf: IsolationForest, x: np.ndarray) -> float:
    """
    Return a relative anomaly severity score in [0, 1].
    The actual anomaly decision is made by Isolation Forest.
    """
    x = np.asarray(x, dtype=float).reshape(1, -1)
    raw = float(clf.decision_function(x)[0])
    offset = float(clf.offset_)
    # decision_function already subtracts offset_, so its anomaly boundary is zero.
    score = -raw / max(abs(offset), 1e-8)
    return float(np.clip(score, 0.0, 1.0))


def get_anomaly_label(clf: IsolationForest, x: np.ndarray) -> int:
    """Return 1 if anomaly, 0 if normal."""
    x = np.asarray(x, dtype=float).reshape(1, -1)
    return int(clf.predict(x)[0] == -1)


def batch_scores(clf: IsolationForest, X: np.ndarray) -> np.ndarray:
    """Return relative anomaly severity scores for feature vectors."""
    raw = clf.decision_function(X)
    return np.clip(
        -raw / max(abs(clf.offset_), 1e-8),
        0.0,
        1.0,
    )


def batch_labels(clf: IsolationForest, X: np.ndarray) -> np.ndarray:
    return (clf.predict(X) == -1).astype(int)
