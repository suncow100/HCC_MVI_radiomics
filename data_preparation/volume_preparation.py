import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk
from PIL import Image

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "dataset" / "269_patients"
MANIFEST_PATH = PROJECT_ROOT / "csv" / "dicom_master.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "volumes"

HOSPITALS = ["H01", "H02", "H03", "H04"]
PHASES = ["Artery", "Portal"]
ID_COLUMNS = ["Hospital", "Patient_ID"]
EXPECTED_PATIENTS = 269

EXPECTED_HOSPITAL_COUNTS = __import__("json").loads((__import__("pathlib").Path(__file__).resolve().parents[1] / "cohort_private.json").read_text(encoding="utf-8"))

# The original dataset was annotated under South Korea's NIA project for liver, gallbladder, and pancreatic cancers.
# In the original annotation scheme, label 7 represents liver tumors.
TUMOR_LABEL = 7

IOP_TOLERANCE = 0.001
POSITION_TOLERANCE_MM = 0.1
SPACING_TOLERANCE_MM = 0.001
GAP_TOLERANCE_MM = 0.05


# DICOM slice headers
def read_ct_slice_headers(series_dir):
    slices = []

    for path in sorted(series_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".dcm":
            continue

        ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)

        if str(getattr(ds, "Modality", "")).upper() != "CT":
            continue

        slices.append({
            "path": path,
            "sop_uid": str(ds.SOPInstanceUID),
            "series_uid": str(ds.SeriesInstanceUID),
            "frame_uid": str(getattr(ds, "FrameOfReferenceUID", "")),
            "ipp": np.asarray(ds.ImagePositionPatient, dtype=float),
            "iop": np.asarray(ds.ImageOrientationPatient, dtype=float),
            "pixel_spacing": np.asarray(ds.PixelSpacing, dtype=float),
            "shape": (int(ds.Rows), int(ds.Columns)),
        })

    if len(slices) < 2:
        raise ValueError("INSUFFICIENT_CT_SLICES")

    return slices


# CT slice sorting
def sort_ct_slices(slices):
    orientations = np.asarray([s["iop"] for s in slices])
    ref_iop = np.median(orientations, axis=0)

    row = ref_iop[:3] / np.linalg.norm(ref_iop[:3])
    col = ref_iop[3:] / np.linalg.norm(ref_iop[3:])
    normal = np.cross(row, col)

    if not np.all(np.isfinite(normal)) or np.linalg.norm(normal) < 1e-8:
        raise ValueError("INVALID_ORIENTATION")

    normal /= np.linalg.norm(normal)

    for s in slices:
        s["position"] = float(np.dot(s["ipp"], normal))

    return sorted(slices, key=lambda s: s["position"]), normal


# Geometry validation
def validate_slice_geometry(slices, normal):
    ref = slices[0]

    if len({s["series_uid"] for s in slices}) != 1:
        raise ValueError("MULTIPLE_SERIES_UID")

    if len({s["sop_uid"] for s in slices}) != len(slices):
        raise ValueError("DUPLICATE_SOP_UID")

    if len({s["frame_uid"] for s in slices if s["frame_uid"]}) > 1:
        raise ValueError("MULTIPLE_FRAME_OF_REFERENCE_UID")

    for s in slices:
        if s["shape"] != ref["shape"]:
            raise ValueError("INCONSISTENT_IMAGE_SHAPE")

        if not np.allclose(s["iop"], ref["iop"], atol=IOP_TOLERANCE, rtol=0):
            raise ValueError("INCONSISTENT_ORIENTATION")

        if not np.allclose(s["pixel_spacing"], ref["pixel_spacing"], atol=SPACING_TOLERANCE_MM, rtol=0):
            raise ValueError("INCONSISTENT_PIXEL_SPACING")

        delta = s["ipp"] - ref["ipp"]
        inplane = delta - np.dot(delta, normal) * normal

        if np.linalg.norm(inplane) > POSITION_TOLERANCE_MM:
            raise ValueError("INPLANE_ORIGIN_MISMATCH")

    positions = np.asarray([s["position"] for s in slices])
    gaps = np.diff(positions)

    if not np.all(np.isfinite(gaps)) or np.any(gaps <= 0.01):
        raise ValueError("INVALID_Z_POSITIONS")

    median_spacing = float(np.median(gaps))

    if not np.allclose(gaps, median_spacing, atol=GAP_TOLERANCE_MM, rtol=0):
        raise ValueError("IRREGULAR_Z_SPACING_REQUIRES_REVIEW")


# CT volume
def load_ct_volume(slices):
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([str(s["path"]) for s in slices])
    image = reader.Execute()

    if image.GetDimension() != 3:
        raise ValueError("CT_NOT_3D")

    if image.GetSize()[2] != len(slices):
        raise ValueError("CT_SLICE_COUNT_MISMATCH")

    return image


# PNG mask mapping
def build_png_uid_map(mask_dir):
    png_files = sorted(p for p in mask_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    uid_map = {}

    if not png_files:
        raise ValueError("NO_PNG_MASKS")

    for path in png_files:
        if "_" not in path.stem:
            raise ValueError(f"INVALID_PNG_FILENAME: {path.name}")

        uid = path.stem.split("_", 1)[1]

        if uid in uid_map:
            raise ValueError(f"DUPLICATE_PNG_UID: {uid}")

        uid_map[uid] = path

    return uid_map


def load_tumor_png(path):
    with Image.open(path) as image:
        arr = np.asarray(image)

    if arr.ndim == 3:
        arr = arr[..., 0]

    if arr.ndim != 2:
        raise ValueError("INVALID_PNG_DIMENSION")

    return (arr == TUMOR_LABEL).astype(np.uint8)


# Tumor mask volume
def create_tumor_volume(image, slices, mask_dir):
    uid_map = build_png_uid_map(mask_dir)
    size_x, size_y, size_z = image.GetSize()

    volume = np.zeros((size_z, size_y, size_x), dtype=np.uint8)
    matched_uids = set()

    for z, s in enumerate(slices):
        uid = s["sop_uid"]
        mask_path = uid_map.get(uid)

        if mask_path is None:
            continue

        mask = load_tumor_png(mask_path)

        if mask.shape != (size_y, size_x):
            raise ValueError(f"MASK_SHAPE_MISMATCH: {mask_path.name}")

        volume[z] = mask
        matched_uids.add(uid)

    for uid in set(uid_map) - matched_uids:
        if load_tumor_png(uid_map[uid]).any():
            raise ValueError("UNMATCHED_TUMOR_PNG")

    if not volume.any():
        raise ValueError("EMPTY_TUMOR_MASK")

    tumor = sitk.GetImageFromArray(volume)
    tumor.CopyInformation(image)

    return tumor


# DICOM master loading
def load_manifest(path):
    df = pd.read_csv(path, dtype=str).fillna("")

    required = ID_COLUMNS + ["Phase", "series_path", "SeriesInstanceUID"]

    if not set(required).issubset(df.columns):
        raise ValueError("MISSING_DICOM_MASTER_COLUMNS")

    for col in required:
        df[col] = df[col].str.strip()

        if df[col].eq("").any():
            raise ValueError(f"EMPTY_VALUE: {col}")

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


def resolve_series_path(row, data_root):
    patient_root = data_root / row["Hospital"] / row["Patient_ID"]
    original = Path(row["series_path"])

    if not patient_root.is_dir():
        raise FileNotFoundError(patient_root)

    if original.is_dir() and original.resolve().is_relative_to(patient_root.resolve()):
        return original

    candidates = sorted(p for p in patient_root.rglob(original.name) if p.is_dir())

    if len(candidates) != 1:
        raise ValueError(f"SERIES_PATH_NOT_UNIQUE: {original.name}")

    return candidates[0]


# Volume preparation
def prepare_volume(row, data_root, output_dir):
    hospital, patient, phase = row["Hospital"], row["Patient_ID"], row["Phase"]

    series_dir = resolve_series_path(row, data_root)
    slices, normal = sort_ct_slices(read_ct_slice_headers(series_dir))

    validate_slice_geometry(slices, normal)

    if slices[0]["series_uid"] != row["SeriesInstanceUID"]:
        raise ValueError("SERIES_INSTANCE_UID_MISMATCH")

    image = load_ct_volume(slices)
    tumor = create_tumor_volume(image, slices, series_dir / "MASK")

    out = output_dir / hospital / patient / phase
    out.mkdir(parents=True, exist_ok=True)

    ct_path = out / "ct.nii.gz"
    tumor_path = out / "tumor.nii.gz"

    sitk.WriteImage(image, str(ct_path), True)
    sitk.WriteImage(tumor, str(tumor_path), True)

    return {
        "Hospital": hospital,
        "Patient_ID": patient,
        "Phase": phase,
        "SeriesInstanceUID": slices[0]["series_uid"],
        "CT_Path": str(ct_path),
        "Tumor_Path": str(tumor_path),
    }


# Main
def main():
    parser = argparse.ArgumentParser(description="Prepare CT and tumor mask volumes.")
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    results, errors = [], []

    for i, (_, row) in enumerate(manifest.iterrows(), 1):
        hospital, patient, phase = row["Hospital"], row["Patient_ID"], row["Phase"]

        print(f"[{i}/{len(manifest)}] {hospital} | {patient} | {phase}")

        try:
            results.append(prepare_volume(row, args.root, args.out))
        except Exception as e:
            errors.append((hospital, patient, phase, str(e)))
            print(f"ERROR: {hospital} | {patient} | {phase} | {e}")

    if errors:
        raise RuntimeError(f"Volume preparation failed: {len(errors)} series")

    args.out.mkdir(parents=True, exist_ok=True)
    output_path = args.out / "volume_manifest.csv"

    pd.DataFrame(results).to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\nCompleted volumes: {len(results)}/{len(manifest)}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
