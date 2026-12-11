import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "outputs" / "roi" / "roi_manifest.csv"
OUTPUT_PATH = PROJECT_ROOT / "csv" / "radiomics_master.csv"

PHASES = ["Artery", "Portal"]
ROI_TYPES = ["Intra", "Peri3", "Peri5", "Peri10"]
ID_COLUMNS = ["Hospital", "Patient_ID"]

EXPECTED_PATIENTS = 269
EXPECTED_FEATURES_PER_ROI = 107
EXPECTED_FEATURES_PER_PHASE = 428
EXPECTED_FEATURES_PER_PATIENT = 856

EXPECTED_HOSPITAL_COUNTS = __import__("json").loads((__import__("pathlib").Path(__file__).resolve().parents[1] / "cohort_private.json").read_text(encoding="utf-8"))

# Radiomics feature classes
FEATURE_CLASS_COUNTS = {
    "firstorder": 18,
    "shape": 14,
    "glcm": 24,
    "glrlm": 16,
    "glszm": 16,
    "gldm": 14,
    "ngtdm": 5,
}

FEATURE_CLASSES = list(FEATURE_CLASS_COUNTS)

# PyRadiomics settings
RADIOMICS_SETTINGS = {
    "binWidth": 25,
    "resampledPixelSpacing": [1.0, 1.0, 1.0],
    "interpolator": sitk.sitkBSpline,
    "normalize": False,
    "removeOutliers": None,
    "correctMask": True,
    "label": 1,
}


# PyRadiomics extractor
def build_extractor():
    extractor = featureextractor.RadiomicsFeatureExtractor(**RADIOMICS_SETTINGS)

    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    extractor.disableAllFeatures()

    for feature_class in FEATURE_CLASSES:
        extractor.enableFeatureClassByName(feature_class)

    return extractor


# Image utilities
def binary_mask(image):
    return sitk.Cast(image > 0, sitk.sitkUInt8)


def same_geometry(a, b):
    return a.GetSize() == b.GetSize() and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4, rtol=0) and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-4, rtol=0) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-6, rtol=0)


def count_voxels(image):
    return int(np.count_nonzero(sitk.GetArrayViewFromImage(image)))


# Manifest validation
def load_manifest(path):
    df = pd.read_csv(path, dtype=str).fillna("")

    required = ID_COLUMNS + ["Phase", "CT_Path"] + [f"{roi}_Path" for roi in ROI_TYPES]

    if not set(required).issubset(df.columns):
        raise ValueError("MISSING_ROI_MANIFEST_COLUMNS")

    for col in required:
        df[col] = df[col].str.strip()

        if df[col].eq("").any():
            raise ValueError(f"MISSING_MANIFEST_VALUE: {col}")

    if df.duplicated(ID_COLUMNS + ["Phase"]).any():
        raise ValueError("DUPLICATE_PATIENT_PHASE")

    if len(df) != EXPECTED_PATIENTS * len(PHASES):
        raise ValueError("SERIES_COUNT_MISMATCH")

    counts = df.groupby("Hospital")["Patient_ID"].nunique().to_dict()

    if counts != EXPECTED_HOSPITAL_COUNTS:
        raise ValueError(f"HOSPITAL_COUNT_MISMATCH: {counts}")

    for (hospital, patient), group in df.groupby(ID_COLUMNS):
        if set(group["Phase"]) != set(PHASES):
            raise ValueError(f"INCOMPLETE_PHASES: {hospital}/{patient}")

    return df.sort_values(ID_COLUMNS + ["Phase"]).reset_index(drop=True)


# Feature validation
def validate_features(features):
    if len(features) != EXPECTED_FEATURES_PER_ROI:
        raise ValueError(f"EXPECTED_{EXPECTED_FEATURES_PER_ROI}_FEATURES_FOUND_{len(features)}")

    for feature_class, expected in FEATURE_CLASS_COUNTS.items():
        count = sum(name.startswith(f"{feature_class}_") for name in features)

        if count != expected:
            raise ValueError(f"FEATURE_CLASS_COUNT_MISMATCH: {feature_class}, expected={expected}, found={count}")

    for name, value in features.items():
        if not np.isfinite(value):
            raise ValueError(f"NONFINITE_FEATURE: {name}")


# Radiomics extraction
def extract_features(extractor, image, mask):
    if not same_geometry(image, mask):
        raise ValueError("CT_ROI_GEOMETRY_MISMATCH")

    if count_voxels(mask) == 0:
        raise ValueError("EMPTY_ROI")

    result = extractor.execute(image, mask)
    features = {name.removeprefix("original_"): float(value) for name, value in result.items() if name.startswith("original_")}

    validate_features(features)

    return features


# Phase-level extraction
def extract_phase(extractor, row):
    phase = row["Phase"]
    image = sitk.ReadImage(str(row["CT_Path"]))

    phase_features = {}

    for roi_type in ROI_TYPES:
        try:
            mask = binary_mask(sitk.ReadImage(str(row[f"{roi_type}_Path"])))
            features = extract_features(extractor, image, mask)
        except Exception as e:
            raise RuntimeError(f"{phase}/{roi_type}: {e}") from e

        for name, value in features.items():
            phase_features[f"{phase}_{roi_type}_{name}"] = value

    if len(phase_features) != EXPECTED_FEATURES_PER_PHASE:
        raise ValueError("PHASE_FEATURE_COUNT_MISMATCH")

    return phase_features


# Patient-level extraction
def extract_patient(extractor, hospital, patient, group):
    record = {
        "Hospital": hospital,
        "Patient_ID": patient,
    }

    for phase in PHASES:
        row = group[group["Phase"] == phase].iloc[0]
        features = extract_phase(extractor, row)

        record.update(features)

        print(f"  {phase}: {len(features)} features")

    if len(record) - len(ID_COLUMNS) != EXPECTED_FEATURES_PER_PATIENT:
        raise ValueError("PATIENT_FEATURE_COUNT_MISMATCH")

    return record


# Radiomics master table
def build_feature_table(records):
    if len(records) != EXPECTED_PATIENTS:
        raise ValueError(f"EXPECTED_{EXPECTED_PATIENTS}_PATIENTS_FOUND_{len(records)}")

    df = pd.DataFrame(records)
    feature_columns = []

    for phase in PHASES:
        for roi_type in ROI_TYPES:
            prefix = f"{phase}_{roi_type}_"
            columns = sorted(c for c in df.columns if c.startswith(prefix))

            if len(columns) != EXPECTED_FEATURES_PER_ROI:
                raise ValueError(f"ROI_FEATURE_COUNT_MISMATCH: {phase}/{roi_type}")

            feature_columns.extend(columns)

    if len(feature_columns) != EXPECTED_FEATURES_PER_PATIENT:
        raise ValueError("TOTAL_FEATURE_COUNT_MISMATCH")

    df = df[ID_COLUMNS + feature_columns]
    df = df.sort_values(ID_COLUMNS).reset_index(drop=True)

    if df.duplicated(ID_COLUMNS).any():
        raise ValueError("DUPLICATE_PATIENT")

    if not np.isfinite(df[feature_columns].to_numpy(dtype=float)).all():
        raise ValueError("INVALID_FEATURE_TABLE")

    return df


# Main
def main():
    parser = argparse.ArgumentParser(description="Extract intratumoral and peritumoral radiomics features.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    extractor = build_extractor()

    records, errors = [], []
    patients = manifest.groupby(ID_COLUMNS)

    for i, ((hospital, patient), group) in enumerate(patients, 1):
        print(f"[{i}/{len(patients)}] {hospital} | {patient}")

        try:
            records.append(extract_patient(extractor, hospital, patient, group))
        except Exception as e:
            errors.append((hospital, patient, str(e)))
            print(f"ERROR: {hospital} | {patient} | {e}")

    if errors or len(records) != EXPECTED_PATIENTS:
        raise RuntimeError(f"Radiomics extraction incomplete: {len(records)}/{EXPECTED_PATIENTS}")

    df = build_feature_table(records)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")

    print(f"\nPatients: {len(df)}")
    print(f"Features per patient: {len(df.columns) - len(ID_COLUMNS)}")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
