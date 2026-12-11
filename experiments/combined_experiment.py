import os

for variable in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[variable] = "1"

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import PROJECT_ROOT, RADIOMICS_CSV, CLINICAL_CSV, ID_COLUMNS, TARGET_COLUMN, OUTER_FOLDS, OUTER_REPEATS, INNER_FOLDS, PARAMETER_GRIDS, SEED
from feature_selection import FeatureSelector, make_folds
from models import make_model
from evaluation import threshold_from_training, calculate_metrics, paired_delong, paired_auc_difference
from radiomics_experiment import read_input, load_data, split_cohort, prepare_inner_folds

# Configuration
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "experiments" / "combined"

REPRESENTATIVE_PHASE = "AP"
REPRESENTATIVE_ROI = "Intra_Peri3"
REPRESENTATIVE_MODEL = "LR"

AFP_THRESHOLD = 400.0

# Model configurations
COMBINED_MODELS = {
    "R": {"radiomics": True, "clinical": []},
    "R+AFP": {"radiomics": True, "clinical": ["AFP400"]},
    "R+TD": {"radiomics": True, "clinical": ["Tumor_Size_CT"]},
    "R+AFP+TD": {"radiomics": True, "clinical": ["AFP400", "Tumor_Size_CT"]},
    "Clinical": {"radiomics": False, "clinical": ["AFP400", "Tumor_Size_CT"]},
}


# Clinical feature preprocessing
def load_combined_data(radiomics_path, clinical_path):
    frame = load_data(radiomics_path, clinical_path)
    clinical = read_input(clinical_path)

    required = ID_COLUMNS + ["AFP", "Tumor_Size_CT"]

    if not set(required).issubset(clinical.columns):
        raise ValueError("Missing required clinical features.")

    clinical = clinical[required].copy()

    for column in ["AFP", "Tumor_Size_CT"]:
        clinical[column] = pd.to_numeric(clinical[column], errors="raise")

    if not np.isfinite(clinical[["AFP", "Tumor_Size_CT"]].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite clinical features.")

    if (clinical["AFP"] < 0).any():
        raise ValueError("AFP must be nonnegative.")

    if (clinical["Tumor_Size_CT"] <= 0).any():
        raise ValueError("CT tumor diameter must be positive.")

    clinical["AFP400"] = (clinical["AFP"] >= AFP_THRESHOLD).astype(int)

    frame = frame.merge(clinical, on=ID_COLUMNS, how="left", validate="one_to_one")

    if frame[["AFP400", "Tumor_Size_CT"]].isna().any().any():
        raise ValueError("Clinical and radiomics patient mismatch.")

    return frame


# Model-specific features
def get_model_features(radiomics_features, model_name):
    specification = COMBINED_MODELS[model_name]

    features = list(radiomics_features) if specification["radiomics"] else []
    features.extend(specification["clinical"])

    if not features:
        raise ValueError(f"No input features: {model_name}")

    if len(features) != len(set(features)):
        raise ValueError(f"Duplicate input features: {model_name}")

    return features


# Hyperparameter tuning
def tune_combined_model(frame, model_name, parts, seed):
    y = frame[TARGET_COLUMN].to_numpy(dtype=int)

    scores = []
    predictions = []

    for variant in range(len(PARAMETER_GRIDS[REPRESENTATIVE_MODEL])):
        pred = np.full(len(frame), np.nan)
        aucs = []

        for inner, (a, b, names) in enumerate(parts):
            features = get_model_features(names, model_name)
            model = make_model(REPRESENTATIVE_MODEL, variant, seed + inner)

            model.fit(frame.iloc[a][features], y[a])

            pred[b] = model.predict_proba(frame.iloc[b][features])[:, 1]

            aucs.append(roc_auc_score(y[b], pred[b]))

        if not np.isfinite(pred).all():
            raise ValueError(f"Incomplete inner OOF predictions: {model_name}")

        scores.append(float(np.mean(aucs)))
        predictions.append(pred)

    variant = int(np.argmax(scores))
    threshold = threshold_from_training(y, predictions[variant])

    return variant, threshold


# Prediction records
def prediction_records(frame, probabilities, threshold, model_name, dataset, repeat=-1, fold=-1):
    return [{
        "Phase": REPRESENTATIVE_PHASE if COMBINED_MODELS[model_name]["radiomics"] else "Clinical",
        "ROI": REPRESENTATIVE_ROI if COMBINED_MODELS[model_name]["radiomics"] else "None",
        "Classifier": REPRESENTATIVE_MODEL,
        "Model": model_name,
        "Dataset": dataset,
        "Repeat": repeat,
        "Outer_Fold": fold,
        "Hospital": row["Hospital"],
        "Patient_ID": row["Patient_ID"],
        "MVI": int(row[TARGET_COLUMN]),
        "Probability": float(probabilities[i]),
        "Threshold": float(threshold),
        "Predicted_Class": int(probabilities[i] >= threshold),
    } for i, (_, row) in enumerate(frame.iterrows())]


# Repeated nested cross-validation
def run_combined_experiment(frame):
    development, external = split_cohort(frame)

    selector = FeatureSelector()

    y = development[TARGET_COLUMN].to_numpy(dtype=int)

    oof = {name: np.full((OUTER_REPEATS, len(development)), np.nan) for name in COMBINED_MODELS}

    predictions = []
    metrics = []

    for repeat in range(OUTER_REPEATS):
        outer_seed = SEED + 100 * repeat

        for fold, (a, b) in enumerate(make_folds(development, OUTER_FOLDS, outer_seed)):
            seed = outer_seed + fold

            train = development.iloc[a].reset_index(drop=True)
            validation = development.iloc[b]

            parts, radiomics_features, _ = prepare_inner_folds(train, selector, REPRESENTATIVE_PHASE, REPRESENTATIVE_ROI, seed)

            for model_name in COMBINED_MODELS:
                features = get_model_features(radiomics_features, model_name)
                variant, threshold = tune_combined_model(train, model_name, parts, seed)

                model = make_model(REPRESENTATIVE_MODEL, variant, seed)
                model.fit(train[features], y[a])

                p = model.predict_proba(validation[features])[:, 1]

                oof[model_name][repeat, b] = p

                predictions.extend(prediction_records(validation, p, threshold, model_name, "development_oof", repeat, fold))

            print(f"Repeat {repeat + 1}/{OUTER_REPEATS} | Fold {fold + 1}/{OUTER_FOLDS}", flush=True)

    # Final feature selection using the entire development cohort
    parts, radiomics_features, _ = prepare_inner_folds(development, selector, REPRESENTATIVE_PHASE, REPRESENTATIVE_ROI, SEED)

    print("\nFinal radiomics features:")

    for feature in radiomics_features:
        print(feature)

    # Final model fitting and independent external validation
    for model_name in COMBINED_MODELS:
        oo = oof[model_name]

        if not np.isfinite(oo).all():
            raise ValueError(f"Incomplete OOF predictions: {model_name}")

        averaged_oof = oo.mean(axis=0)
        repeat_aucs = [roc_auc_score(y, p) for p in oo]

        threshold = threshold_from_training(y, averaged_oof)
        variant, _ = tune_combined_model(development, model_name, parts, SEED)

        features = get_model_features(radiomics_features, model_name)

        model = make_model(REPRESENTATIVE_MODEL, variant, SEED)
        model.fit(development[features], y)

        external_p = model.predict_proba(external[features])[:, 1]

        context = {
            "Model": model_name,
            "Classifier": REPRESENTATIVE_MODEL,
            "Phase": REPRESENTATIVE_PHASE if COMBINED_MODELS[model_name]["radiomics"] else "Clinical",
            "ROI": REPRESENTATIVE_ROI if COMBINED_MODELS[model_name]["radiomics"] else "None",
            "N_Radiomics_Features": len(radiomics_features) if COMBINED_MODELS[model_name]["radiomics"] else 0,
            "N_Clinical_Features": len(COMBINED_MODELS[model_name]["clinical"]),
            "N_Total_Features": len(features),
            "Selected_Features": ";".join(features),
            "Parameters": json.dumps(PARAMETER_GRIDS[REPRESENTATIVE_MODEL][variant], sort_keys=True),
            "Repeat_AUC_Mean": float(np.mean(repeat_aucs)),
            "Repeat_AUC_SD": float(np.std(repeat_aucs, ddof=1)),
        }

        metrics.append({
            **context,
            "Dataset": "development_oof_mean",
            **calculate_metrics(y, averaged_oof, threshold, development["Hospital"], bootstrap=True),
        })

        metrics.append({
            **context,
            "Dataset": "external",
            **calculate_metrics(external[TARGET_COLUMN], external_p, threshold, external["Hospital"], bootstrap=True),
        })

        predictions.extend(prediction_records(development, averaged_oof, threshold, model_name, "development_oof_mean"))
        predictions.extend(prediction_records(external, external_p, threshold, model_name, "external"))

        print(f"\n{model_name}")
        print(f"  Development AUC: {roc_auc_score(y, averaged_oof):.3f}")
        print(f"  External AUC: {roc_auc_score(external[TARGET_COLUMN], external_p):.3f}")
        print(f"  Threshold: {threshold:.4f}")
        print(f"  Features: {len(features)}")

    return pd.DataFrame(metrics), pd.DataFrame(predictions)


# Paired external comparisons
def compare_combined_models(predictions):
    external = predictions[predictions["Dataset"] == "external"]

    groups = {name: group.sort_values(ID_COLUMNS).reset_index(drop=True) for name, group in external.groupby("Model")}

    comparisons = [
        ("R+AFP", "R"),
        ("R+TD", "R"),
        ("R+AFP+TD", "R"),
        ("R+AFP+TD", "R+AFP"),
        ("R+AFP+TD", "R+TD"),
        ("R", "Clinical"),
        ("R+AFP", "Clinical"),
        ("R+TD", "Clinical"),
        ("R+AFP+TD", "Clinical"),
    ]

    rows = []

    for augmented_name, baseline_name in comparisons:
        augmented = groups[augmented_name]
        baseline = groups[baseline_name]

        if not augmented[ID_COLUMNS + ["MVI"]].equals(baseline[ID_COLUMNS + ["MVI"]]):
            raise ValueError("Paired comparison patient mismatch.")

        y = augmented["MVI"].to_numpy(dtype=int)
        pa = augmented["Probability"].to_numpy(dtype=float)
        pb = baseline["Probability"].to_numpy(dtype=float)

        rows.append({
            "Model": augmented_name,
            "Baseline_Model": baseline_name,
            "N": len(y),
            "N_Positive": int(y.sum()),
            "AUC_Model": float(roc_auc_score(y, pa)),
            "AUC_Baseline": float(roc_auc_score(y, pb)),
            **paired_delong(y, pa, pb),
            **paired_auc_difference(y, pa, pb, augmented["Hospital"]),
        })

    return pd.DataFrame(rows)


# Result validation
def validate_results(metrics, predictions, frame):
    development, external = split_cohort(frame)

    if len(metrics) != len(COMBINED_MODELS) * 2:
        raise ValueError("Metric row count mismatch.")

    if set(metrics["Model"]) != set(COMBINED_MODELS):
        raise ValueError("Missing model results.")

    if set(predictions["Model"]) != set(COMBINED_MODELS):
        raise ValueError("Missing model predictions.")

    for model_name in COMBINED_MODELS:
        group = predictions[predictions["Model"] == model_name]

        internal = group[group["Dataset"] == "development_oof_mean"]
        external_pred = group[group["Dataset"] == "external"]
        repeated = group[group["Dataset"] == "development_oof"]

        for actual, expected in [(internal, development), (external_pred, external)]:
            if len(actual) != len(expected):
                raise ValueError(f"Prediction count mismatch: {model_name}")

            if actual.duplicated(ID_COLUMNS).any():
                raise ValueError(f"Duplicate predictions: {model_name}")

            actual_truth = actual[ID_COLUMNS + ["MVI"]].sort_values(ID_COLUMNS).reset_index(drop=True)
            expected_truth = expected[ID_COLUMNS + [TARGET_COLUMN]].rename(columns={TARGET_COLUMN: "MVI"}).sort_values(ID_COLUMNS).reset_index(drop=True)

            if not actual_truth.equals(expected_truth):
                raise ValueError(f"Patient or outcome mismatch: {model_name}")

        for repeat in range(OUTER_REPEATS):
            current = repeated[repeated["Repeat"] == repeat]

            if len(current) != len(development) or current.duplicated(ID_COLUMNS).any():
                raise ValueError(f"Incomplete repeated OOF predictions: {model_name}")

            actual_truth = current[ID_COLUMNS + ["MVI"]].sort_values(ID_COLUMNS).reset_index(drop=True)
            expected_truth = development[ID_COLUMNS + [TARGET_COLUMN]].rename(columns={TARGET_COLUMN: "MVI"}).sort_values(ID_COLUMNS).reset_index(drop=True)

            if not actual_truth.equals(expected_truth):
                raise ValueError(f"Repeated OOF patient mismatch: {model_name}")

        raw_mean = repeated.groupby(ID_COLUMNS)["Probability"].mean().sort_index()
        saved_mean = internal.set_index(ID_COLUMNS)["Probability"].sort_index()

        if not raw_mean.index.equals(saved_mean.index) or not np.allclose(raw_mean, saved_mean, atol=1e-12, rtol=0):
            raise ValueError(f"Averaged OOF prediction mismatch: {model_name}")

        threshold = threshold_from_training(internal["MVI"], internal["Probability"])

        if not np.allclose(external_pred["Threshold"], threshold, atol=1e-12, rtol=0):
            raise ValueError(f"External threshold mismatch: {model_name}")

        for dataset, data in [("development_oof_mean", internal), ("external", external_pred)]:
            saved = metrics[(metrics["Model"] == model_name) & (metrics["Dataset"] == dataset)]

            if len(saved) != 1:
                raise ValueError(f"Duplicate metric rows: {model_name}/{dataset}")

            calculated_auc = roc_auc_score(data["MVI"], data["Probability"])

            if not np.isclose(saved["AUC"].iloc[0], calculated_auc, atol=1e-12, rtol=0):
                raise ValueError(f"AUC mismatch: {model_name}/{dataset}")


# Main
def main():
    parser = argparse.ArgumentParser(description="Evaluate radiomics models combined with clinical features.")
    parser.add_argument("--radiomics-csv", type=Path, default=RADIOMICS_CSV)
    parser.add_argument("--clinical-csv", type=Path, default=CLINICAL_CSV)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    frame = load_combined_data(args.radiomics_csv, args.clinical_csv)
    development, external = split_cohort(frame)

    print(f"Development: {len(development)} patients")
    print(f"External: {len(external)} patients")
    print(f"Representative model: {REPRESENTATIVE_PHASE} | {REPRESENTATIVE_ROI} | {REPRESENTATIVE_MODEL}")
    print(f"Models: {', '.join(COMBINED_MODELS)}")

    metrics, predictions = run_combined_experiment(frame)

    validate_results(metrics, predictions, frame)

    comparisons = compare_combined_models(predictions)

    metrics = metrics.sort_values(["Model", "Dataset"]).reset_index(drop=True)
    predictions = predictions.sort_values(["Model", "Dataset", "Repeat", "Outer_Fold"] + ID_COLUMNS).reset_index(drop=True)

    args.out.mkdir(parents=True, exist_ok=True)

    metrics.to_csv(args.out / "model_performance.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(args.out / "predictions.csv", index=False, encoding="utf-8-sig")
    comparisons.to_csv(args.out / "clinical_comparison.csv", index=False, encoding="utf-8-sig")

    print("\nCombined model performance:")

    summary = metrics.pivot(index="Model", columns="Dataset", values="AUC")
    summary = summary.reindex(COMBINED_MODELS.keys())

    print(summary.round(3).to_string())
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
