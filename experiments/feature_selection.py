import hashlib
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mutual_info_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler

from config import ID_COLUMNS, TARGET_COLUMN, PHASES, ROIS, MRMR_K, MRMR_BINS, LASSO_C, SELECTION_FOLDS, CORRELATION_ABS_RHO


# Stratified cross-validation
def make_folds(frame, n_splits, seed):
    y = frame[TARGET_COLUMN]

    if y.nunique() != 2 or y.value_counts().min() < n_splits:
        raise ValueError(f"Insufficient class counts for {n_splits}-fold cross-validation.")

    strata = frame["Hospital"] + "_" + y.astype(str)
    target = strata if strata.value_counts().min() >= n_splits else y

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    return list(splitter.split(frame, target))


# Logistic regression compatibility
def lr_penalty(kind):
    version = tuple(int(x) for x in sklearn.__version__.split(".")[:2])

    return {"l1_ratio": 1.0 if kind == "l1" else 0.0} if version >= (1, 8) else {"penalty": kind}


# mRMR feature selection
def select_mrmr(train, columns, seed):
    keep = [c for c in columns if train[c].std(ddof=0) > 0]

    if not keep:
        raise ValueError("No features remain after zero-variance filtering.")

    x = train[keep].to_numpy(dtype=float)
    y = train[TARGET_COLUMN].to_numpy(dtype=int)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", FutureWarning)

        discretizer = KBinsDiscretizer(n_bins=MRMR_BINS, encode="ordinal", strategy="quantile", subsample=None, random_state=seed)
        xd = discretizer.fit_transform(x).astype(np.int32)

    relevance = np.array([mutual_info_score(xd[:, i], y) for i in range(xd.shape[1])])

    selected = [int(np.argmax(relevance))]
    remaining = set(range(len(keep))) - set(selected)
    redundancy = np.zeros(len(keep), dtype=float)

    for _ in range(min(MRMR_K, len(keep)) - 1):
        last = selected[-1]
        rem = np.array(sorted(remaining))

        redundancy[rem] += [mutual_info_score(xd[:, j], xd[:, last]) for j in rem]
        score = relevance[rem] / (redundancy[rem] / len(selected) + 1e-6)

        j = int(rem[np.argmax(score)])

        selected.append(j)
        remaining.remove(j)

    return [keep[i] for i in selected]


# LASSO logistic regression
def make_lasso(c, seed):
    return LogisticRegression(C=c, **lr_penalty("l1"), solver="saga", class_weight=None, max_iter=10000, tol=1e-4, random_state=seed)


# Region-specific feature selection
def select_block(train, columns, seed):
    prepared = []
    prepared_names = []

    for i, (a, b) in enumerate(make_folds(train, SELECTION_FOLDS, seed)):
        names = select_mrmr(train.iloc[a], columns, seed + i)

        scaler = StandardScaler().fit(train.iloc[a][names])

        xa = scaler.transform(train.iloc[a][names])
        xb = scaler.transform(train.iloc[b][names])
        ya = train.iloc[a][TARGET_COLUMN]
        yb = train.iloc[b][TARGET_COLUMN]

        prepared.append((xa, xb, ya, yb))
        prepared_names.append(names)

    names = select_mrmr(train, columns, seed)

    x = StandardScaler().fit_transform(train[names])
    y = train[TARGET_COLUMN]

    scores, models, fold_selections = [], [], []

    for c in LASSO_C:
        aucs = []
        selected_in_folds = []

        for i, (xa, xb, ya, yb) in enumerate(prepared):
            model = make_lasso(c, seed + i).fit(xa, ya)

            selected_in_folds.append([n for n, v in zip(prepared_names[i], model.coef_[0]) if abs(v) > 1e-10])
            aucs.append(roc_auc_score(yb, model.decision_function(xb)))

        model = make_lasso(c, seed).fit(x, y)

        models.append(model)
        fold_selections.append(selected_in_folds)

        scores.append({
            "C": c,
            "AUC": float(np.mean(aucs)),
            "SE": float(np.std(aucs, ddof=1) / np.sqrt(len(aucs))),
            "N_Nonzero": int((np.abs(model.coef_[0]) > 1e-10).sum()),
        })

    table = pd.DataFrame(scores)
    valid = table[table["N_Nonzero"] > 0]

    if valid.empty:
        raise ValueError("No features were selected by the predefined LASSO grid.")

    # One-standard-error rule
    best = valid.loc[valid["AUC"].idxmax()]
    chosen = valid[valid["AUC"] >= best["AUC"] - best["SE"] - 1e-12].sort_values(["N_Nonzero", "C"]).iloc[0]

    chosen_index = LASSO_C.index(float(chosen["C"]))
    fitted = models[chosen_index]

    selected = [name for name, value in zip(names, fitted.coef_[0]) if abs(value) > 1e-10]

    local_selections = fold_selections[chosen_index]
    counts = {name: sum(name in picked for picked in local_selections) for name in columns}
    frequency = {name: count / len(local_selections) for name, count in counts.items()}

    return {
        "selected": selected,
        "mrmr_features": names,
        "lasso_C": float(chosen["C"]),
        "selection_frequency": frequency,
        "coefficients": dict(zip(names, fitted.coef_[0].tolist())),
    }


# Post-LASSO correlation filtering
def filter_correlated_features(train, names, selection_frequency):
    names = list(names)

    if len(names) < 2:
        return names

    scores = {name: float(selection_frequency[name]) for name in names}

    if any(not np.isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
        raise ValueError("Invalid selection frequency.")

    corr = train[names].corr(method="spearman").abs()

    ranked = sorted(names, key=lambda name: (-scores[name], name))
    kept = []

    for feature in ranked:
        conflicts = [k for k in kept if np.isfinite(corr.loc[feature, k]) and corr.loc[feature, k] >= CORRELATION_ABS_RHO]

        if not conflicts:
            kept.append(feature)

    kept = [name for name in names if name in set(kept)]

    if not kept:
        raise ValueError("No features remain after correlation filtering.")

    if not all(abs(float(corr.loc[a, b])) < CORRELATION_ABS_RHO for i, a in enumerate(kept) for b in kept[i + 1:]):
        raise ValueError("Residual correlation exceeds the predefined threshold.")

    return kept


# Training-only feature selector
class FeatureSelector:
    def __init__(self):
        self.cache = {}

    def select(self, train, phase, roi, seed):
        phase_names = PHASES[phase]
        roi_names = ROIS[roi]

        selected = []
        metadata = []

        for region in roi_names:
            columns = [c for c in train.columns if len(c.split("_")) >= 3 and c.split("_")[0] in phase_names and c.split("_")[1] == region]

            if not columns:
                raise ValueError(f"No radiomics features found for {phase}/{region}.")

            data_hash = hashlib.sha256(pd.util.hash_pandas_object(train[ID_COLUMNS + [TARGET_COLUMN] + columns], index=False).to_numpy().tobytes()).hexdigest()

            key = (data_hash, tuple(columns), seed)

            if key not in self.cache:
                self.cache[key] = select_block(train, columns, seed)

            meta = self.cache[key]

            selected.extend(meta["selected"])
            metadata.append(meta)

        if len(selected) != len(set(selected)):
            raise ValueError("Duplicate selected radiomics features.")

        frequency = {name: value for meta in metadata for name, value in meta["selection_frequency"].items()}

        selected = filter_correlated_features(train, selected, frequency)

        return selected, metadata
