from pathlib import Path
import re

import numpy as np
from scipy.stats import kurtosis, skew

FEATURES = Path(__file__).resolve().parents[1] / "data/raw/UCI HAR Dataset/features.txt"
AXES = {"X": 0, "Y": 1, "Z": 2}
BANDS = ((1, 8), (9, 16), (17, 24), (25, 32), (33, 40), (41, 48), (49, 56), (57, 64), (1, 16), (17, 32), (33, 48), (49, 64), (1, 24), (25, 48))


def _burg(x, order=4):
    x = np.asarray(x, dtype=np.float64)
    forward, backward = x[1:].copy(), x[:-1].copy()
    a = np.array([1.0])
    for _ in range(order):
        denom = np.sum(forward * forward + backward * backward)
        reflection = 0.0 if denom == 0 else -2 * np.sum(forward * backward) / denom
        a = np.r_[a, 0.0] + reflection * np.r_[0.0, a[::-1]]
        forward, backward = forward[1:] + reflection * backward[1:], backward[:-1] + reflection * forward[:-1]
    return a[1:]


def _entropy(rows):
    values = np.empty(len(rows))
    for i, row in enumerate(rows):
        levels = np.rint(np.clip(row, 0, 1) * 255).astype(np.uint8)
        counts = np.bincount(levels, minlength=256)
        p = counts[counts > 0] / len(row)
        values[i] = -np.sum(p * np.log2(p))
    return values


def _features(data, vector=False):
    if vector:
        data = data[..., None]
    n, length, channels = data.shape
    stats = {
        "mean": data.mean(axis=1),
        "std": data.std(axis=1, ddof=1),
        "mad": np.mean(np.abs(data - np.mean(data, axis=1, keepdims=True)), axis=1),
        "max": data.max(axis=1),
        "min": data.min(axis=1),
        "energy": np.mean(data * data, axis=1),
        "iqr": np.percentile(data, 75, axis=1, method="hazen") - np.percentile(data, 25, axis=1, method="hazen"),
        "entropy": np.stack([_entropy(data[:, :, c]) for c in range(channels)], axis=1),
    }
    stats["sma"] = np.mean(np.sum(np.abs(data), axis=2), axis=1) if channels == 3 else np.mean(np.abs(data[:, :, 0]), axis=1)
    if not vector:
        stats["arCoeff"] = np.array([[[*_burg(data[i, :, c])] for c in range(3)] for i in range(n)])
        stats["correlation"] = np.array([np.corrcoef(row.T)[np.triu_indices(3, 1)] for row in data])
    else:
        stats["arCoeff"] = np.array([_burg(data[i, :, 0]) for i in range(n)])
    if vector is False and length == 64:
        stats["maxInds"] = np.argmax(np.abs(data), axis=1)
        weights = np.arange(1, 65, dtype=np.float64)[None, :, None]
        den = np.sum(np.abs(data), axis=1)
        stats["meanFreq"] = np.divide(np.sum(np.abs(data) * weights, axis=1), den, out=np.zeros_like(den), where=den != 0)
        stats["skewness"] = skew(data, axis=1, bias=False, nan_policy="omit")
        stats["kurtosis"] = kurtosis(data, axis=1, bias=False, nan_policy="omit")
    elif vector and length == 64:
        stats["maxInds"] = np.argmax(np.abs(data[:, :, 0]), axis=1)
        weights = np.arange(1, 65, dtype=np.float64)[None, :]
        den = np.sum(np.abs(data[:, :, 0]), axis=1)
        stats["meanFreq"] = np.divide(np.sum(np.abs(data[:, :, 0]) * weights, axis=1), den, out=np.zeros_like(den), where=den != 0)
        stats["skewness"] = skew(data[:, :, 0], axis=1, bias=False, nan_policy="omit")[:, None]
        stats["kurtosis"] = kurtosis(data[:, :, 0], axis=1, bias=False, nan_policy="omit")[:, None]
    return stats


def _angle(a, b):
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cos = np.divide(np.sum(a * b, axis=1), den, out=np.zeros_like(den), where=den != 0)
    return np.arccos(np.clip(cos, -1, 1))


def _continuous_window_gradient(windows, subjects):
    x = np.asarray(windows, dtype=np.float64)
    subjects = np.asarray(subjects)
    if x.ndim != 3 or len(subjects) != len(x) or x.shape[1] % 2:
        raise ValueError("windows and subjects must align; window length must be even")
    half, result, start = x.shape[1] // 2, np.empty_like(x), 0
    for end in range(1, len(x) + 1):
        joined = end < len(x) and subjects[end] == subjects[end - 1] and np.allclose(x[end - 1, half:], x[end, :half], atol=1e-6, rtol=0)
        if joined:
            continue
        segment = np.concatenate([x[start:start + 1], *[x[j:j + 1, half:] for j in range(start + 1, end)]], axis=1)[0]
        derivative = np.diff(segment, axis=0, prepend=segment[:1])
        for j in range(start, end):
            offset = (j - start) * half
            result[j] = derivative[offset:offset + x.shape[1]]
        start = end
    return result


def extract_uci_features(windows, subjects=None):
    """Return unscaled UCI features from (N, 128, 9) filtered inertial windows."""
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (128, 9) or not np.isfinite(x).all():
        raise ValueError("windows must be finite with shape (N, 128, 9)")
    body, gyro, total = x[..., :3], x[..., 3:6], x[..., 6:9]
    gravity = total - body
    if subjects is None:
        acc_jerk = np.diff(body, axis=1, prepend=body[:, :1])
        gyro_jerk = np.diff(gyro, axis=1, prepend=gyro[:, :1])
    else:
        acc_jerk = _continuous_window_gradient(body, subjects)
        gyro_jerk = _continuous_window_gradient(gyro, subjects)
    time = {"tBodyAcc": body, "tGravityAcc": gravity, "tBodyAccJerk": acc_jerk, "tBodyGyro": gyro, "tBodyGyroJerk": gyro_jerk}
    time.update({
        "tBodyAccMag": np.linalg.norm(body, axis=2),
        # UCI duplicates tBodyAccMag
        "tGravityAccMag": np.linalg.norm(body, axis=2),
        "tBodyAccJerkMag": np.linalg.norm(acc_jerk, axis=2),
        "tBodyGyroMag": np.linalg.norm(gyro, axis=2),
        "tBodyGyroJerkMag": np.linalg.norm(gyro_jerk, axis=2),
    })
    freq = {}
    for name in ("tBodyAcc", "tBodyAccJerk", "tBodyGyro"):
        freq["f" + name[1:]] = np.abs(np.fft.fft(time[name], axis=1) / 128)[:, 1:65]
    for target, source in (("fBodyAccMag", "tBodyAccMag"), ("fBodyBodyAccJerkMag", "tBodyAccJerkMag"), ("fBodyBodyGyroMag", "tBodyGyroMag"), ("fBodyBodyGyroJerkMag", "tBodyGyroJerkMag")):
        freq[target] = np.abs(np.fft.fft(time[source], axis=1) / 128)[:, 1:65]
    cache = {name: _features(value, value.ndim == 2) for name, value in {**time, **freq}.items()}
    if not FEATURES.exists():
        raise FileNotFoundError(f"UCI feature list missing: {FEATURES}")
    names = [line.split(maxsplit=1)[1].strip() for line in FEATURES.read_text().splitlines()]
    columns, band_counts = [], {}
    for name in names:
        if name.startswith("angle("):
            means = {k: v.mean(axis=1) for k, v in time.items() if v.ndim == 3}
            gravity_mean = means["tGravityAcc"]
            angle_map = {
                "angle(tBodyAccMean,gravity)": _angle(means["tBodyAcc"], gravity_mean),
                "angle(tBodyAccJerkMean),gravityMean)": _angle(means["tBodyAccJerk"], gravity_mean),
                "angle(tBodyGyroMean,gravityMean)": _angle(means["tBodyGyro"], gravity_mean),
                "angle(tBodyGyroJerkMean,gravityMean)": _angle(means["tBodyGyroJerk"], gravity_mean),
                "angle(X,gravityMean)": _angle(np.broadcast_to([1., 0., 0.], gravity_mean.shape), gravity_mean),
                "angle(Y,gravityMean)": _angle(np.broadcast_to([0., 1., 0.], gravity_mean.shape), gravity_mean),
                "angle(Z,gravityMean)": _angle(np.broadcast_to([0., 0., 1.], gravity_mean.shape), gravity_mean),
            }
            columns.append(angle_map[name])
            continue
        signal, expression = name.split("-", 1)
        match = re.fullmatch(r"([A-Za-z]+)\(\)(.*)", expression) or re.fullmatch(r"([A-Za-z]+)-(.*)", expression) or re.fullmatch(r"([A-Za-z]+)", expression)
        if not match:
            raise ValueError(f"Unsupported UCI feature: {name}")
        op, suffix = match.group(1), (match.group(2) if match.lastindex > 1 else "").lstrip("-")
        source = signal
        s = cache[source]
        if op == "bandsEnergy":
            occurrence = band_counts.get(signal, 0)
            band_counts[signal] = occurrence + 1
            axis, band = divmod(occurrence, len(BANDS))
            low, high = BANDS[band]
            columns.append(np.sum(np.abs(freq[signal][:, low - 1:high, axis]) ** 2, axis=1))
        elif op == "correlation":
            pair = suffix.split(",")
            col = {("X", "Y"): 0, ("X", "Z"): 1, ("Y", "Z"): 2}[tuple(pair)]
            columns.append(s[op][:, col])
        elif op == "arCoeff":
            order = int(suffix.split(",")[-1]) - 1 if "," in suffix else int(suffix[-1]) - 1
            axis = AXES[suffix.split(",")[0][-1]] if "," in suffix else None
            columns.append(s[op][:, axis, order] if axis is not None else s[op][:, order])
        elif op in ("mean", "std", "mad", "max", "min", "energy", "iqr", "entropy", "sma", "maxInds", "meanFreq", "skewness", "kurtosis"):
            axis = AXES[suffix] if suffix in AXES else None
            val = s[op]
            columns.append(val if val.ndim == 1 else val[:, axis] if axis is not None else val[:, 0])
        else:
            raise ValueError(f"Unsupported UCI feature operation: {name}")
    return np.stack(columns, axis=1).astype(np.float32)


def fit_feature_scaler(raw_train):
    raw_train = np.asarray(raw_train, dtype=np.float64)
    if raw_train.ndim != 2 or not np.isfinite(raw_train).all():
        raise ValueError("raw_train must be a finite 2D feature matrix")
    return raw_train.min(axis=0), raw_train.max(axis=0)


def normalize_features(raw, minimum, maximum):
    raw, minimum, maximum = np.asarray(raw), np.asarray(minimum), np.asarray(maximum)
    if raw.ndim != 2 or minimum.shape != (raw.shape[1],) or maximum.shape != minimum.shape:
        raise ValueError("feature scaler dimensions do not match")
    scale = 2 / np.where(maximum > minimum, maximum - minimum, 1)
    return np.clip((raw - minimum) * scale - 1, -1, 1).astype(np.float32)


def parity_error(reproduced, reference):
    reproduced, reference = np.asarray(reproduced), np.asarray(reference)
    if reproduced.shape != reference.shape:
        raise ValueError(f"Feature shape mismatch: {reproduced.shape} != {reference.shape}")
    return float(np.max(np.abs(reproduced - reference)))
