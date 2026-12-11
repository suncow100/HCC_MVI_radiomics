import argparse
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import SimpleITK as sitk

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "outputs" / "volumes" / "volume_manifest.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "segmentation"

PHASES = ["Artery", "Portal"]
ID_COLUMNS = ["Hospital", "Patient_ID"]
EXPECTED_PATIENTS = 269
TOTALSEG_BIN = "TotalSegmentator"
DEFAULT_DEVICE = "gpu"

EXPECTED_HOSPITAL_COUNTS = __import__("json").loads((__import__("pathlib").Path(__file__).resolve().parents[1] / "cohort_private.json").read_text(encoding="utf-8"))


# Image utilities
def binary_mask(image):
    return sitk.Cast(image > 0, sitk.sitkUInt8)


def count_voxels(image):
    return int(np.count_nonzero(sitk.GetArrayViewFromImage(image)))


def same_geometry(a, b):
    return a.GetSize() == b.GetSize() and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4, rtol=0) and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-4, rtol=0) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-6, rtol=0)


def align_mask(mask, reference):
    return sitk.Resample(binary_mask(mask), reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)


# TotalSegmentator
def resolve_totalseg_bin(value):
    path = Path(value)

    if path.is_file():
        return str(path.resolve())

    found = shutil.which(value)

    if found is None:
        raise FileNotFoundError("TotalSegmentator executable not found")

    return found


def run_totalsegmentator(ct_path, executable, device):
    with TemporaryDirectory(prefix="totalseg_") as temp_dir:
        output_dir = Path(temp_dir)

        cmd = [executable, "-i", str(ct_path), "-o", str(output_dir), "--roi_subset", "liver", "--device", device, "--nr_thr_saving", "1"]

        subprocess.run(cmd, check=True)

        liver_path = output_dir / "liver.nii.gz"

        if not liver_path.is_file():
            raise FileNotFoundError("LIVER_MASK_NOT_CREATED")

        return binary_mask(sitk.ReadImage(str(liver_path)))


# Manifest validation
def load_manifest(path):
    df = pd.read_csv(path, dtype=str).fillna("")

    required = ID_COLUMNS + ["Phase", "CT_Path", "Tumor_Path"]

    if not set(required).issubset(df.columns):
        raise ValueError("MISSING_VOLUME_MANIFEST_COLUMNS")

    for col in required:
        df[col] = df[col].str.strip()

        if df[col].eq("").any():
            raise ValueError(f"EMPTY_MANIFEST_VALUE: {col}")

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


# Liver segmentation
def segment_liver(row, output_dir, executable, device):
    hospital, patient, phase = row["Hospital"], row["Patient_ID"], row["Phase"]

    ct_path = Path(row["CT_Path"])
    tumor_path = Path(row["Tumor_Path"])

    image = sitk.ReadImage(str(ct_path))
    tumor = binary_mask(sitk.ReadImage(str(tumor_path)))

    if not same_geometry(image, tumor):
        raise ValueError("CT_TUMOR_GEOMETRY_MISMATCH")

    if count_voxels(tumor) == 0:
        raise ValueError("EMPTY_TUMOR_MASK")

    native_liver = run_totalsegmentator(ct_path, executable, device)

    if count_voxels(native_liver) == 0:
        raise ValueError("EMPTY_NATIVE_LIVER_MASK")

    liver = align_mask(native_liver, image)

    if count_voxels(liver) == 0:
        raise ValueError("EMPTY_ALIGNED_LIVER_MASK")

    if not same_geometry(image, liver):
        raise ValueError("CT_LIVER_GEOMETRY_MISMATCH")

    out = output_dir / hospital / patient / phase
    out.mkdir(parents=True, exist_ok=True)

    liver_path = out / "liver.nii.gz"

    sitk.WriteImage(liver, str(liver_path), True)

    tumor_fraction = count_voxels(sitk.And(tumor, liver)) / count_voxels(tumor)

    print(f"  Tumor inside liver: {tumor_fraction:.3f}")

    return {
        "Hospital": hospital,
        "Patient_ID": patient,
        "Phase": phase,
        "CT_Path": str(ct_path),
        "Tumor_Path": str(tumor_path),
        "Liver_Path": str(liver_path),
    }


# Main
def main():
    parser = argparse.ArgumentParser(description="Liver segmentation using TotalSegmentator.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--totalseg-bin", default=TOTALSEG_BIN)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    args = parser.parse_args()

    review_path = args.out / "qc" / "segmentation_review.csv"

    if review_path.exists():
        raise FileExistsError(f"Existing segmentation review must be preserved: {review_path}")

    executable = resolve_totalseg_bin(args.totalseg_bin)
    manifest = load_manifest(args.manifest)

    results, errors = [], []

    for i, (_, row) in enumerate(manifest.iterrows(), 1):
        hospital, patient, phase = row["Hospital"], row["Patient_ID"], row["Phase"]

        print(f"[{i}/{len(manifest)}] {hospital} | {patient} | {phase}")

        try:
            results.append(segment_liver(row, args.out, executable, args.device))
        except Exception as e:
            errors.append((hospital, patient, phase, str(e)))
            print(f"ERROR: {hospital} | {patient} | {phase} | {e}")

    if errors:
        raise RuntimeError(f"Liver segmentation failed: {len(errors)} series")

    args.out.mkdir(parents=True, exist_ok=True)
    output_path = args.out / "liver_segmentation_manifest.csv"

    pd.DataFrame(results).to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\nCompleted liver masks: {len(results)}/{len(manifest)}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
