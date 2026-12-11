import os

for variable in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[variable] = "1"

import argparse
import itertools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import RADIOMICS_CSV, CLINICAL_CSV, OUTPUT_DIR, ID_COLUMNS, TARGET_COLUMN, DEVELOPMENT_HOSPITALS, EXTERNAL_HOSPITALS, EXPECTED_PATIENTS, EXPECTED_DEVELOPMENT, EXPECTED_EXTERNAL, EXPECTED_FEATURES, EXPECTED_HOSPITAL_COUNTS, PHASES, ROIS, MODELS, OUTER_FOLDS, OUTER_REPEATS, INNER_FOLDS, PARAMETER_GRIDS, SEED, WORKERS
from feature_selection import FeatureSelector, make_folds
from models import make_model
from evaluation import threshold_from_training, calculate_metrics, paired_delong, paired_auc_difference, holm_adjust


# Master CSV loading
def read_input(path):
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={col: str for col in ID_COLUMNS})
    df.columns = df.columns.str.strip()

    if not set(ID_COLUMNS).issubset(df.columns):
        raise ValueError(f"Missing patient identifiers: {path}")

    if df.columns.duplicated().any():
        raise ValueError(f"Duplicate columns: {path}")

    for col in ID_COLUMNS:
        df[col] = df[col].fillna("").str.strip()

        if df[col].eq("").any():
            raise ValueError(f"Empty patient identifier: {col}")

    if df.duplicated(ID_COLUMNS).any():
        raise ValueError(f"Duplicate patients: {path}")

    return df


def load_data(radiomics_path, clinical_path):
    rad = read_input(radiomics_path)
    clin = read_input(clinical_path)

    if TARGET_COLUMN not in clin.columns:
        raise ValueError("Missing MVI column.")

    phase_names = {p for values in PHASES.values() for p in values}
    roi_names = {r for values in ROIS.values() for r in values}

    features = [c for c in rad.columns if len(c.split("_")) >= 3 and c.split("_")[0] in phase_names and c.split("_")[1] in roi_names]

    if len(features) != EXPECTED_FEATURES:
        raise ValueError(f"Expected {EXPECTED_FEATURES} radiomics features, found {len(features)}.")

    for phase in phase_names:
        for roi in roi_names:
            columns = [c for c in features if c.startswith(f"{phase}_{roi}_")]

            if len(columns) != 107:
                raise ValueError(f"Invalid feature count: {phase}/{roi}")

    rad_keys = set(map(tuple, rad[ID_COLUMNS].to_numpy()))
    clin_keys = set(map(tuple, clin[ID_COLUMNS].to_numpy()))

    if rad_keys != clin_keys:
        raise ValueError("Clinical and radiomics patient IDs do not match.")

    frame = rad[ID_COLUMNS + features].merge(clin[ID_COLUMNS + [TARGET_COLUMN]], on=ID_COLUMNS, how="left", validate="one_to_one")

    if len(frame) != EXPECTED_PATIENTS:
        raise ValueError("Patient count mismatch.")

    counts = frame.groupby("Hospital")["Patient_ID"].nunique().to_dict()

    if counts != EXPECTED_HOSPITAL_COUNTS:
        raise ValueError(f"Hospital count mismatch: {counts}")

    numeric = features + [TARGET_COLUMN]
    values = frame[numeric].apply(pd.to_numeric, errors="raise")

    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite model inputs.")

    frame = pd.concat([frame[ID_COLUMNS], values], axis=1)

    if set(frame[TARGET_COLUMN]) != {0, 1}:
        raise ValueError("MVI labels must be binary.")

    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(int)
    frame["row_id"] = np.arange(len(frame))

    return frame


# Cohort allocation
def split_cohort(frame):
    development = frame[frame["Hospital"].isin(DEVELOPMENT_HOSPITALS)].reset_index(drop=True)
    external = frame[frame["Hospital"].isin(EXTERNAL_HOSPITALS)].reset_index(drop=True)

    if len(development) != EXPECTED_DEVELOPMENT or len(external) != EXPECTED_EXTERNAL:
        raise ValueError("Cohort size mismatch.")

    if set(development["row_id"]) & set(external["row_id"]):
        raise ValueError("Development and external cohorts overlap.")

    if development[TARGET_COLUMN].nunique() != 2 or external[TARGET_COLUMN].nunique() != 2:
        raise ValueError("Both cohorts must contain both outcome classes.")

    return development, external


# Inner-fold feature selection
def prepare_inner_folds(frame, selector, phase, roi, seed):
    parts = []

    for inner, (a, b) in enumerate(make_folds(frame, INNER_FOLDS, seed)):
        names, _ = selector.select(frame.iloc[a], phase, roi, seed + inner)
        parts.append((a, b, names))

    names, metadata = selector.select(frame, phase, roi, seed)

    return parts, names, metadata


# Hyperparameter tuning
def tune_model(frame, family, parts, seed):
    y = frame[TARGET_COLUMN].to_numpy(dtype=int)

    scores = []
    predictions = []

    for variant in range(len(PARAMETER_GRIDS[family])):
        pred = np.full(len(frame), np.nan)
        aucs = []

        for inner, (a, b, names) in enumerate(parts):
            model = make_model(family, variant, seed + inner)

            model.fit(frame.iloc[a][names], y[a])

            pred[b] = model.predict_proba(frame.iloc[b][names])[:, 1]

            aucs.append(roc_auc_score(y[b], pred[b]))

        scores.append(float(np.mean(aucs)))
        predictions.append(pred)

    variant = int(np.argmax(scores))
    threshold = threshold_from_training(y, predictions[variant])

    return variant, threshold


# Prediction records
def prediction_records(frame, probabilities, threshold, phase, roi, family, dataset, repeat=-1, fold=-1):
    return [{
        "Phase": phase,
        "ROI": roi,
        "Model": family,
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
def run_configuration(frame, phase, roi):
    development, external = split_cohort(frame)

    selector = FeatureSelector()
    y = development[TARGET_COLUMN].to_numpy(dtype=int)

    oof = {family: np.full((OUTER_REPEATS, len(development)), np.nan) for family in MODELS}

    predictions = []
    metrics = []
    selected_features = []

    for repeat in range(OUTER_REPEATS):
        outer_seed = SEED + 100 * repeat

        for fold, (a, b) in enumerate(make_folds(development, OUTER_FOLDS, outer_seed)):
            seed = outer_seed + fold
            train = development.iloc[a].reset_index(drop=True)

            parts, names, metadata = prepare_inner_folds(train, selector, phase, roi, seed)

            for family in MODELS:
                variant, threshold = tune_model(train, family, parts, seed)

                model = make_model(family, variant, seed)
                model.fit(train[names], y[a])

                p = model.predict_proba(development.iloc[b][names])[:, 1]
                oof[family][repeat, b] = p

                predictions.extend(prediction_records(development.iloc[b], p, threshold, phase, roi, family, "development_oof", repeat, fold))

            for meta in metadata:
                for feature in meta["selected"]:
                    selected_features.append({
                        "Phase": phase,
                        "ROI": roi,
                        "Scope": "outer_train",
                        "Repeat": repeat,
                        "Outer_Fold": fold,
                        "Feature": feature,
                        "LASSO_C": meta["lasso_C"],
                        "Selection_Frequency": meta["selection_frequency"][feature],
                        "Retained_After_Correlation": feature in names,
                    })

            print(f"{phase} | {roi} | Repeat {repeat + 1}/{OUTER_REPEATS} | Fold {fold + 1}/{OUTER_FOLDS}", flush=True)

    # Final feature selection using the entire development cohort
    parts, names, metadata = prepare_inner_folds(development, selector, phase, roi, SEED)

    for meta in metadata:
        for feature in meta["selected"]:
            selected_features.append({
                "Phase": phase,
                "ROI": roi,
                "Scope": "final_train",
                "Repeat": -1,
                "Outer_Fold": -1,
                "Feature": feature,
                "LASSO_C": meta["lasso_C"],
                "Selection_Frequency": meta["selection_frequency"][feature],
                "Retained_After_Correlation": feature in names,
            })

    # Final model fitting and independent external validation
    for family in MODELS:
        oo = oof[family]

        if not np.isfinite(oo).all():
            raise ValueError("Incomplete OOF predictions.")

        averaged_oof = oo.mean(axis=0)
        repeat_aucs = [roc_auc_score(y, p) for p in oo]

        threshold = threshold_from_training(y, averaged_oof)
        variant, _ = tune_model(development, family, parts, SEED)

        model = make_model(family, variant, SEED)
        model.fit(development[names], y)

        external_p = model.predict_proba(external[names])[:, 1]

        context = {
            "Phase": phase,
            "ROI": roi,
            "Model": family,
            "N_Selected_Features": len(names),
            "Selected_Features": ";".join(names),
            "Parameters": json.dumps(PARAMETER_GRIDS[family][variant], sort_keys=True),
            "Repeat_AUC_Mean": float(np.mean(repeat_aucs)),
            "Repeat_AUC_SD": float(np.std(repeat_aucs, ddof=1)),
        }

        metrics.append({
            **context,
            "Dataset": "development_oof_mean",
            **calculate_metrics(y, averaged_oof, threshold, development["Hospital"]),
        })

        metrics.append({
            **context,
            "Dataset": "external",
            **calculate_metrics(external[TARGET_COLUMN], external_p, threshold, external["Hospital"], bootstrap=True),
        })

        predictions.extend(prediction_records(development, averaged_oof, threshold, phase, roi, family, "development_oof_mean"))
        predictions.extend(prediction_records(external, external_p, threshold, phase, roi, family, "external"))

    return metrics, predictions, selected_features


# Incremental peritumoral value
def compare_peritumoral_models(predictions):
    external = predictions[predictions["Dataset"] == "external"]

    groups = {key: group.sort_values(ID_COLUMNS).reset_index(drop=True) for key, group in external.groupby(["Phase", "ROI", "Model"])}

    rows = []

    for phase, family in itertools.product(PHASES, MODELS):
        baseline = groups[(phase, "Intra", family)]

        for roi in ["Intra_Peri3", "Intra_Peri5", "Intra_Peri10"]:
            augmented = groups[(phase, roi, family)]

            if not augmented[ID_COLUMNS + ["MVI"]].equals(baseline[ID_COLUMNS + ["MVI"]]):
                raise ValueError("Paired comparison patient mismatch.")

            y = augmented["MVI"].to_numpy(dtype=int)
            pa = augmented["Probability"].to_numpy(dtype=float)
            pb = baseline["Probability"].to_numpy(dtype=float)

            rows.append({
                "Phase": phase,
                "ROI": roi,
                "Model": family,
                "Baseline_ROI": "Intra",
                "AUC_Intra": roc_auc_score(y, pb),
                "AUC_Intra_Peri": roc_auc_score(y, pa),
                **paired_delong(y, pa, pb),
                **paired_auc_difference(y, pa, pb, augmented["Hospital"]),
            })

    df = pd.DataFrame(rows)
    df["P_Holm"] = holm_adjust(df["P_Value"])

    return df


# Result validation
def validate_results(metrics, predictions):
    keys = ["Phase", "ROI", "Model"]

    expected = len(PHASES) * len(ROIS) * len(MODELS)

    if expected != 105:
        raise ValueError("Unexpected experimental design.")

    if len(metrics[keys].drop_duplicates()) != expected:
        raise ValueError("Incomplete experiment results.")

    if len(metrics) != expected * 2:
        raise ValueError("Metric row count mismatch.")

    for _, group in predictions.groupby(keys):
        internal = group[group["Dataset"] == "development_oof_mean"]
        external = group[group["Dataset"] == "external"]
        repeated = group[group["Dataset"] == "development_oof"]

        if len(internal) != EXPECTED_DEVELOPMENT or len(external) != EXPECTED_EXTERNAL:
            raise ValueError("Prediction count mismatch.")

        if internal.duplicated(ID_COLUMNS).any() or external.duplicated(ID_COLUMNS).any():
            raise ValueError("Duplicate patient predictions.")

        for repeat in range(OUTER_REPEATS):
            current = repeated[repeated["Repeat"] == repeat]

            if len(current) != EXPECTED_DEVELOPMENT or current.duplicated(ID_COLUMNS).any():
                raise ValueError("Incomplete repeated OOF predictions.")

        raw_mean = repeated.groupby(ID_COLUMNS)["Probability"].mean().sort_index()
        saved_mean = internal.set_index(ID_COLUMNS)["Probability"].sort_index()

        if not raw_mean.index.equals(saved_mean.index) or not np.allclose(raw_mean, saved_mean, atol=1e-12, rtol=0):
            raise ValueError("Averaged OOF prediction mismatch.")


# Main
def main():
    parser = argparse.ArgumentParser(description="Radiomics-based MVI prediction using repeated nested cross-validation.")
    parser.add_argument("--radiomics-csv", type=Path, default=RADIOMICS_CSV)
    parser.add_argument("--clinical-csv", type=Path, default=CLINICAL_CSV)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be positive.")

    frame = load_data(args.radiomics_csv, args.clinical_csv)
    development, external = split_cohort(frame)

    print(f"Development: {len(development)} patients")
    print(f"External: {len(external)} patients")
    print(f"Total configurations: {len(PHASES) * len(ROIS) * len(MODELS)}")

    tasks = list(itertools.product(PHASES, ROIS))

    metric_rows = []
    prediction_rows = []
    feature_rows = []

    if args.workers == 1:
        for phase, roi in tasks:
            metrics, predictions, features = run_configuration(frame, phase, roi)

            metric_rows.extend(metrics)
            prediction_rows.extend(predictions)
            feature_rows.extend(features)

    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            futures = [executor.submit(run_configuration, frame, phase, roi) for phase, roi in tasks]

            for i, future in enumerate(as_completed(futures), 1):
                metrics, predictions, features = future.result()

                metric_rows.extend(metrics)
                prediction_rows.extend(predictions)
                feature_rows.extend(features)

                print(f"Completed configurations: {i}/{len(tasks)}", flush=True)

    metrics = pd.DataFrame(metric_rows).sort_values(["Phase", "ROI", "Model", "Dataset"])
    predictions = pd.DataFrame(prediction_rows).sort_values(["Phase", "ROI", "Model", "Dataset", "Repeat", "Outer_Fold"] + ID_COLUMNS)
    features = pd.DataFrame(feature_rows).sort_values(["Phase", "ROI", "Scope", "Repeat", "Outer_Fold", "Feature"])

    validate_results(metrics, predictions)

    comparisons = compare_peritumoral_models(predictions)

    args.out.mkdir(parents=True, exist_ok=True)

    metrics.to_csv(args.out / "model_performance.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(args.out / "predictions.csv", index=False, encoding="utf-8-sig")
    features.to_csv(args.out / "selected_features.csv", index=False, encoding="utf-8-sig")
    comparisons.to_csv(args.out / "peritumoral_comparison.csv", index=False, encoding="utf-8-sig")

    print(f"Completed 105 radiomics configurations.")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
