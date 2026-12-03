from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "data/raw/UCI HAR Dataset"
CHANNELS = ("body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z", "total_acc_x", "total_acc_y", "total_acc_z")


def load_split(split, root=ROOT):
    base = Path(root) / split
    features = np.loadtxt(base / f"X_{split}.txt", dtype=np.float32)
    labels = np.loadtxt(base / f"y_{split}.txt", dtype=np.int64) - 1
    subjects = np.loadtxt(base / f"subject_{split}.txt", dtype=np.int64)
    signals = np.stack([np.loadtxt(base / "Inertial Signals" / f"{name}_{split}.txt", dtype=np.float32) for name in CHANNELS], axis=-1)
    if features.shape != (len(labels), 561) or signals.shape != (len(labels), 128, 9) or len(subjects) != len(labels):
        raise ValueError(f"Invalid {split} shapes: X={features.shape}, signals={signals.shape}, y={labels.shape}, subjects={subjects.shape}")
    if not all(np.isfinite(a).all() for a in (features, signals)) or not np.isin(labels, range(6)).all():
        raise ValueError(f"Invalid values in {split}")
    return {"features": features, "signals": signals, "y": labels, "subjects": subjects}


def audit(root=ROOT):
    train, test = load_split("train", root), load_split("test", root)
    overlap = set(train["subjects"]) & set(test["subjects"])
    if overlap or len(set(train["subjects"])) != 21 or len(set(test["subjects"])) != 9:
        raise ValueError(f"Unexpected subject split: overlap={overlap}")
    return {"train_windows": len(train["y"]), "test_windows": len(test["y"]), "train_subjects": len(set(train["subjects"])), "test_subjects": len(set(test["subjects"])), "feature_count": train["features"].shape[1], "signal_shape": list(train["signals"].shape[1:])}


def sample_strata(y, subjects, fraction, seed):
    rng, selected = np.random.default_rng(seed), []
    for subject in np.unique(subjects):
        for label in np.unique(y):
            ids = np.flatnonzero((subjects == subject) & (y == label))
            if len(ids):
                selected.extend(rng.choice(ids, max(1, round(len(ids) * fraction)), replace=False))
    return np.asarray(selected, dtype=int)


def corrupt(x, kind, severity, rng, channel_std=None):
    x = np.array(x, dtype=np.float32, copy=True)
    if kind == "noise":
        return x + rng.normal(0, severity * channel_std, size=x.shape).astype(np.float32)
    if kind == "dropout":
        x[..., rng.choice(x.shape[-1], size=int(severity), replace=False)] = 0
        return x
    if kind == "sampling":
        stride = int(round(50 / severity))  # severity is target Hz
        if severity not in (25, 12.5):
            raise ValueError("Sampling rate must be 25 or 12.5 Hz")
        source_t = np.arange(0, 128, stride)
        return np.stack([[np.interp(np.arange(128), source_t, x[i, source_t, c]) for c in range(9)] for i in range(len(x))]).transpose(0, 2, 1).astype(np.float32)
    raise ValueError(f"Unknown corruption: {kind}")
