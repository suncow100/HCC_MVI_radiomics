import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from config import BOOTSTRAP_ITERATIONS, SEED


# Youden index
def threshold_from_training(y, p):
    fpr, tpr, thresholds = roc_curve(y, p)
    valid = np.isfinite(thresholds)

    return float(thresholds[valid][np.argmax((tpr - fpr)[valid])])


# Hospital-outcome stratified bootstrap
def auc_bootstrap(y, p, hospital, iterations=BOOTSTRAP_ITERATIONS, seed=SEED + 2026):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    hospital = np.asarray(hospital)

    if len(np.unique(y)) < 2 or iterations < 1:
        return np.full(max(1, iterations), np.nan)

    rng = np.random.default_rng(seed)
    indices = []

    for h in sorted(set(hospital)):
        for label in [0, 1]:
            group = np.flatnonzero((hospital == h) & (y == label))

            if len(group):
                indices.append(rng.choice(group, (iterations, len(group)), replace=True))

    ix = np.concatenate(indices, axis=1)

    labels = y[ix]
    ranks = rankdata(p[ix], axis=1)

    positives = labels.sum(axis=1)
    negatives = len(y) - positives

    return ((ranks * labels).sum(axis=1) - positives * (positives + 1) / 2) / (positives * negatives)


# Performance metrics
def calculate_metrics(y, p, threshold, hospital, bootstrap=False):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid predicted probabilities.")

    positive = y == 1
    negative = ~positive
    pred = p >= threshold

    both = positive.any() and negative.any()

    result = {
        "N": len(y),
        "N_Positive": int(positive.sum()),
        "N_Negative": int(negative.sum()),
        "AUC": float(roc_auc_score(y, p)) if both else np.nan,
        "Average_Precision": float(average_precision_score(y, p)) if both else np.nan,
        "Brier": float(brier_score_loss(y, p)),
        "Sensitivity": float(pred[positive].mean()) if positive.any() else np.nan,
        "Specificity": float((~pred[negative]).mean()) if negative.any() else np.nan,
        "PPV": float(y[pred].mean()) if pred.any() else np.nan,
        "NPV": float((1 - y[~pred]).mean()) if (~pred).any() else np.nan,
        "TP": int((positive & pred).sum()),
        "FN": int((positive & ~pred).sum()),
        "TN": int((negative & ~pred).sum()),
        "FP": int((negative & pred).sum()),
        "Mean_Probability": float(p.mean()),
        "Observed_Rate": float(y.mean()),
        "Threshold": float(threshold),
        "AUC_CI_Lower": np.nan,
        "AUC_CI_Upper": np.nan,
    }

    if bootstrap and both:
        draws = auc_bootstrap(y, p, hospital)
        result["AUC_CI_Lower"], result["AUC_CI_Upper"] = np.quantile(draws, [0.025, 0.975])

    return result


# Paired DeLong test
def paired_delong(y, augmented, baseline):
    y = np.asarray(y, dtype=int)
    scores = np.asarray([augmented, baseline], dtype=float)

    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite paired predictions.")

    m = int((y == 1).sum())
    n = int((y == 0).sum())

    if min(m, n) < 2:
        delta = float(roc_auc_score(y, scores[0]) - roc_auc_score(y, scores[1])) if min(m, n) > 0 else np.nan

        return {"Delta_AUC": delta, "P_Value": np.nan, "DeLong_SE": np.nan}

    pos = scores[:, y == 1]
    neg = scores[:, y == 0]

    h = (pos[:, :, None] > neg[:, None, :]).astype(float)
    h += 0.5 * (pos[:, :, None] == neg[:, None, :])

    vpos = h.mean(axis=2)
    vneg = h.mean(axis=1)
    aucs = h.mean(axis=(1, 2))

    covariance = np.cov(vpos, ddof=1) / m + np.cov(vneg, ddof=1) / n
    variance = float(np.array([1.0, -1.0]) @ covariance @ np.array([1.0, -1.0]))

    delta = float(aucs[0] - aucs[1])

    if variance <= 1e-15:
        p = 1.0 if abs(delta) < 1e-12 else np.nan

        return {"Delta_AUC": delta, "P_Value": p, "DeLong_SE": 0.0}

    se = np.sqrt(variance)
    p = float(2 * norm.sf(abs(delta / se)))

    return {"Delta_AUC": delta, "P_Value": p, "DeLong_SE": float(se)}


# Paired AUC difference confidence interval
def paired_auc_difference(y, augmented, baseline, hospital):
    a = auc_bootstrap(y, augmented, hospital)
    b = auc_bootstrap(y, baseline, hospital)

    lower, upper = np.quantile(a - b, [0.025, 0.975])

    return {
        "Delta_CI_Lower": float(lower),
        "Delta_CI_Upper": float(upper),
    }


# Holm adjustment
def holm_adjust(values):
    p = np.asarray(values, dtype=float)
    result = np.full(len(p), np.nan)

    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid], kind="stable")]

    if len(order):
        result[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(order)))))

    return result
