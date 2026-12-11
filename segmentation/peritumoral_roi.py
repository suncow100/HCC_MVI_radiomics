import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REVIEW_PATH = PROJECT_ROOT / "outputs" / "segmentation" / "qc" / "segmentation_review.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "roi"

PHASES = ["Artery", "Portal"]
RADII_MM = [3, 5, 10]
ID_COLUMNS = ["Hospital", "Patient_ID"]
EXPECTED_PATIENTS = 269

EXPECTED_HOSPITAL_COUNTS = __import__("json").loads((__import__("pathlib").Path(__file__).resolve().parents[1] / "cohort_private.json").read_text(encoding="utf-8"))


# Image utilities
def binary_mask(image):
    return sitk.Cast(image > 0, sitk.sitkUInt8)


def count_voxels(image):
    return int(np.count_nonzero(sitk.GetArrayViewFromImage(image)))


def same_geometry(a, b):
    return a.GetSize() == b.GetSize() and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4, rtol=0) and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-4, rtol=0) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-6, rtol=0)


def touches_boundary(mask):
    arr = sitk.GetArrayViewFromImage(mask) > 0

    return bool(arr[0].any() or arr[-1].any() or arr[:, 0, :].any() or arr[:, -1, :].any() or arr[:, :, 0].any() or arr[:, :, -1].any())


# Euclidean distance map
def calculate_distance_map(tumor):
    tumor = binary_mask(tumor)

    if count_voxels(tumor) == 0:
        raise ValueError("EMPTY_TUMOR_MASK")

    return sitk.SignedMaurerDistanceMap(tumor, insideIsPositive=False, squaredDistance=False, useImageSpacing=True)


# Peritumoral expansion
def make_ring(distance, tumor, radius_mm):
    ring = (distance > 0) & (distance <= float(radius_mm)) & (tumor == 0)

    return sitk.Cast(ring, sitk.sitkUInt8)


# Liver intersection
def clip_to_liver(ring, tumor, liver):
    clipped = (ring > 0) & (tumor == 0) & (liver > 0)

    return sitk.Cast(clipped, sitk.sitkUInt8)


# ROI validation
def validate_nested_rings(rings):
    radii = sorted(rings)

    for inner, outer in zip(radii[:-1], radii[1:]):
        inner_arr = sitk.GetArrayViewFromImage(rings[inner]) > 0
        outer_arr = sitk.GetArrayViewFromImage(rings[outer]) > 0

        if np.any(inner_arr & ~outer_arr):
            raise ValueError(f"NON_NESTED_ROIS: Peri{inner}, Peri{outer}")


def validate_clipped_roi(roi, tumor, liver, radius):
    roi_arr = sitk.GetArrayViewFromImage(roi) > 0
    tumor_arr = sitk.GetArrayViewFromImage(tumor) > 0
    liver_arr = sitk.GetArrayViewFromImage(liver) > 0

    if not roi_arr.any():
        raise ValueError(f"PERI{radius}_EMPTY")

    if np.any(roi_arr & tumor_arr):
        raise ValueError(f"PERI{radius}_TUMOR_OVERLAP")

    if np.any(roi_arr & ~liver_arr):
        raise ValueError(f"PERI{radius}_OUTSIDE_LIVER")


# Review validation
def load_approved_cases(path):
    df = pd.read_csv(path, dtype=str).fillna("")

    required = ID_COLUMNS + ["Phase", "CT_Path", "Tumor_Path", "Liver_Path", "Review_Status"]

    if not set(required).issubset(df.columns):
        raise ValueError("MISSING_REVIEW_COLUMNS")

    for col in required:
        df[col] = df[col].str.strip()

        if df[col].eq("").any():
            raise ValueError(f"EMPTY_REVIEW_VALUE: {col}")

    if df.duplicated(ID_COLUMNS + ["Phase"]).any():
        raise ValueError("DUPLICATE_PATIENT_PHASE")

    df["Review_Status"] = df["Review_Status"].str.upper()
    unapproved = df[df["Review_Status"] != "APPROVED"]

    if not unapproved.empty:
        print(unapproved[ID_COLUMNS + ["Phase", "Review_Status"]].to_string(index=False))
        raise ValueError("UNAPPROVED_SEGMENTATION_EXISTS")

    if len(df) != EXPECTED_PATIENTS * len(PHASES):
        raise ValueError("SERIES_COUNT_MISMATCH")

    counts = df.groupby("Hospital")["Patient_ID"].nunique().to_dict()

    if counts != EXPECTED_HOSPITAL_COUNTS:
        raise ValueError(f"HOSPITAL_COUNT_MISMATCH: {counts}")

    for (hospital, patient), group in df.groupby(ID_COLUMNS):
        if set(group["Phase"]) != set(PHASES):
            raise ValueError(f"INCOMPLETE_PHASES: {hospital}/{patient}")

    return df.sort_values(ID_COLUMNS + ["Phase"]).reset_index(drop=True)


# ROI generation
def generate_rois(row, output_dir):
    hospital, patient, phase = row["Hospital"], row["Patient_ID"], row["Phase"]

    image = sitk.ReadImage(str(row["CT_Path"]))
    tumor = binary_mask(sitk.ReadImage(str(row["Tumor_Path"])))
    liver = binary_mask(sitk.ReadImage(str(row["Liver_Path"])))

    if not same_geometry(image, tumor) or not same_geometry(image, liver):
        raise ValueError("CT_MASK_GEOMETRY_MISMATCH")

    if count_voxels(liver) == 0:
        raise ValueError("EMPTY_LIVER_MASK")

    distance = calculate_distance_map(tumor)

    raw_rings = {r: make_ring(distance, tumor, r) for r in RADII_MM}
    clipped_rings = {r: clip_to_liver(raw_rings[r], tumor, liver) for r in RADII_MM}

    validate_nested_rings(raw_rings)
    validate_nested_rings(clipped_rings)

    for r in RADII_MM:
        if touches_boundary(raw_rings[r]):
            raise ValueError(f"PERI{r}_TOUCHES_VOLUME_BOUNDARY")

        validate_clipped_roi(clipped_rings[r], tumor, liver, r)

    out = output_dir / hospital / patient / phase
    out.mkdir(parents=True, exist_ok=True)

    intra_path = out / "intra.nii.gz"

    sitk.WriteImage(tumor, str(intra_path), True)

    record = {
        "Hospital": hospital,
        "Patient_ID": patient,
        "Phase": phase,
        "CT_Path": row["CT_Path"],
        "Intra_Path": str(intra_path),
    }

    for r in RADII_MM:
        clipped_path = out / f"peri{r}.nii.gz"

        sitk.WriteImage(clipped_rings[r], str(clipped_path), True)

        record[f"Peri{r}_Path"] = str(clipped_path)

    return record


# Main
def main():
    parser = argparse.ArgumentParser(description="Generate liver-constrained peritumoral ROIs.")
    parser.add_argument("--review", type=Path, default=REVIEW_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    manifest = load_approved_cases(args.review)
    results, errors = [], []

    for i, (_, row) in enumerate(manifest.iterrows(), 1):
        hospital, patient, phase = row["Hospital"], row["Patient_ID"], row["Phase"]

        print(f"[{i}/{len(manifest)}] {hospital} | {patient} | {phase}")

        try:
            results.append(generate_rois(row, args.out))
        except Exception as e:
            errors.append((hospital, patient, phase, str(e)))
            print(f"ERROR: {hospital} | {patient} | {phase} | {e}")

    if errors:
        raise RuntimeError(f"ROI generation failed: {len(errors)} series")

    args.out.mkdir(parents=True, exist_ok=True)
    output_path = args.out / "roi_manifest.csv"

    pd.DataFrame(results).to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\nCompleted ROI sets: {len(results)}/{len(manifest)}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
