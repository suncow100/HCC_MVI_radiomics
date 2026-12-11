import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from pydicom.multival import MultiValue

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "dataset" / "269_patients"
OUTPUT_PATH = PROJECT_ROOT / "csv" / "dicom_master.csv"

HOSPITALS = ["H01", "H02", "H03", "H04"]
PHASES = ["Artery", "Portal"]
ID_COLUMNS = ["Hospital", "Patient_ID"]

EXPECTED_PATIENTS = 269
EXPECTED_SERIES = 538
DEFAULT_WORKERS = 8
POSITION_TOL = 1e-3

EXPECTED_HOSPITAL_COUNTS = __import__("json").loads((__import__("pathlib").Path(__file__).resolve().parents[1] / "cohort_private.json").read_text(encoding="utf-8"))

# DICOM tags
DICOM_TAGS = [
    "SeriesDescription",
    "SeriesInstanceUID",
    "Manufacturer",
    "ManufacturerModelName",
    "KVP",
    "ConvolutionKernel",
    "PixelSpacing",
    "SliceThickness",
]

# DICOM master columns
MASTER_COLUMNS = [
    "Hospital",
    "Patient_ID",
    "Phase",
    "SeriesDescription",
    "Manufacturer",
    "ManufacturerModelName",
    "KVP",
    "ConvolutionKernel",
    "pixel_spacing_x",
    "pixel_spacing_y",
    "z_spacing_median",
    "SliceThickness",
    "slice_thickness_mm",
    "n_ct_slices",
    "has_mask_dir",
    "mask_n_files",
    "SeriesInstanceUID",
    "series_path",
]


# Basic utilities
def safe_float(value):
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return np.nan


def dicom_value(ds, name):
    value = ds.get(name, None)

    if value is None:
        return ""

    if isinstance(value, (list, MultiValue)):
        return "\\".join(str(x).strip() for x in value)

    return str(value).strip()


def parse_vector(value, length):
    if value is None:
        return None

    try:
        vector = np.asarray(value, dtype=float)

        if vector.shape != (length,) or not np.isfinite(vector).all():
            return None

        return vector
    except (ValueError, TypeError):
        return None


# CT phase classification
def classify_phase(series_description):
    desc = str(series_description).strip().lower()
    compact = desc.replace(" ", "").replace("_", "").replace("-", "")

    if not desc:
        return "Unknown"

    if compact in {"a", "ap", "3phasea"} or any(key in desc for key in ["arterial", "artery", "aretrial", "art phase", "art_phase"]):
        return "Artery"

    if compact in {"d", "3phased"} or any(key in desc for key in ["delay", "delayed", "equilibrium"]):
        return "Delay"

    if compact in {"p", "v", "pv", "pvp", "3phasev"} or any(key in desc for key in ["portal", "venous", "venos", "veno", "pv phase", "pv_phase"]):
        return "Portal"

    if any(key in desc for key in ["pre", "noncontrast", "non contrast", "non-contrast", "unenhanced", "nonenhanced", "non-enhanced"]):
        return "Pre"

    if any(key in desc for key in ["scout", "topogram", "localizer", "surview"]):
        return "Scout"

    return "Other"


# DICOM series discovery
def find_series_dirs(patient_dir):
    series_dirs = []

    for root, dirs, files in os.walk(patient_dir):
        dirs[:] = sorted(d for d in dirs if d.upper() != "MASK")

        series_dir = Path(root)

        if (series_dir / "MASK").is_dir() and any(filename.lower().endswith(".dcm") for filename in files):
            series_dirs.append(series_dir)

    return sorted(series_dirs)


def build_jobs(data_root):
    jobs, patient_keys = [], []

    for hospital in HOSPITALS:
        hospital_root = data_root / hospital

        if not hospital_root.is_dir():
            raise FileNotFoundError(hospital_root)

        patient_dirs = sorted(p for p in hospital_root.iterdir() if p.is_dir() and not p.name.startswith("."))

        if len(patient_dirs) != EXPECTED_HOSPITAL_COUNTS[hospital]:
            raise ValueError(f"HOSPITAL_COUNT_MISMATCH: {hospital}, {len(patient_dirs)}")

        for patient_dir in patient_dirs:
            patient_keys.append((hospital, patient_dir.name))
            jobs.extend((hospital, patient_dir.name, series_dir) for series_dir in find_series_dirs(patient_dir))

        print(f"{hospital}: {len(patient_dirs)} patients")

    return jobs, set(patient_keys)


# DICOM slice header
def read_slice_header(path):
    ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)

    if dicom_value(ds, "Modality").upper() != "CT":
        return None

    record = {
        "ipp": parse_vector(ds.get("ImagePositionPatient"), 3),
        "iop": parse_vector(ds.get("ImageOrientationPatient"), 6),
        "instance_number": safe_float(dicom_value(ds, "InstanceNumber")),
        "sop_uid": dicom_value(ds, "SOPInstanceUID"),
    }

    record.update({tag: dicom_value(ds, tag) for tag in DICOM_TAGS})

    return record


# Actual interslice spacing
def calculate_z_spacing(slices):
    orientations = [s["iop"] for s in slices if s["iop"] is not None]
    positions = [s["ipp"] for s in slices if s["ipp"] is not None]

    if len(positions) < 2:
        return np.nan

    normal = None

    if orientations:
        ref_iop = np.median(np.asarray(orientations), axis=0)
        row = ref_iop[:3]
        col = ref_iop[3:]

        if np.linalg.norm(row) > 0 and np.linalg.norm(col) > 0:
            row = row / np.linalg.norm(row)
            col = col / np.linalg.norm(col)
            normal = np.cross(row, col)

            if np.linalg.norm(normal) > 0:
                normal = normal / np.linalg.norm(normal)
            else:
                normal = None

    projected = sorted(float(np.dot(ipp, normal)) if normal is not None else float(ipp[2]) for ipp in positions)

    unique_positions = []

    for position in projected:
        if not unique_positions or abs(position - unique_positions[-1]) > POSITION_TOL:
            unique_positions.append(position)

    if len(unique_positions) < 2:
        return np.nan

    gaps = np.abs(np.diff(unique_positions))
    gaps = gaps[gaps > POSITION_TOL]

    return float(np.median(gaps)) if len(gaps) else np.nan


# Representative DICOM slice
def select_representative_slice(slices):
    valid = [s for s in slices if np.isfinite(s["instance_number"])]

    return min(valid, key=lambda s: s["instance_number"]) if valid else slices[0]


# DICOM series extraction
def scan_series(job):
    hospital, patient, series_dir = job

    files = sorted(p for p in series_dir.iterdir() if p.is_file() and p.suffix.lower() == ".dcm")
    mask_dir = series_dir / "MASK"

    slices, errors = [], []

    for path in files:
        try:
            record = read_slice_header(path)

            if record is not None:
                slices.append(record)
        except Exception as e:
            errors.append(f"{path.name}: {e}")

    if not slices:
        return None, errors

    representative = select_representative_slice(slices)
    phase = classify_phase(representative["SeriesDescription"])

    if phase not in PHASES:
        return None, errors

    series_uids = {s["SeriesInstanceUID"] for s in slices}
    sop_uids = [s["sop_uid"] for s in slices]

    if len(series_uids) != 1 or "" in series_uids:
        errors.append("INVALID_SERIES_INSTANCE_UID")

    if "" in sop_uids or len(set(sop_uids)) != len(sop_uids):
        errors.append("INVALID_SOP_INSTANCE_UID")

    mask_n_files = sum(p.is_file() for p in mask_dir.iterdir())
    mask_n_png = sum(p.is_file() and p.suffix.lower() == ".png" for p in mask_dir.iterdir())

    if mask_n_png == 0:
        errors.append("NO_PNG_MASKS")

    if len(slices) < 2:
        errors.append("INSUFFICIENT_CT_SLICES")

    pixel_spacing = representative["PixelSpacing"].split("\\")
    pixel_x = safe_float(pixel_spacing[1]) if len(pixel_spacing) == 2 else np.nan
    pixel_y = safe_float(pixel_spacing[0]) if len(pixel_spacing) == 2 else np.nan

    z_spacing = calculate_z_spacing(slices)

    if not np.isfinite(z_spacing) or z_spacing <= 0:
        errors.append("INVALID_Z_SPACING")

    record = {
        "Hospital": hospital,
        "Patient_ID": patient,
        "Phase": phase,
        "SeriesDescription": representative["SeriesDescription"],
        "Manufacturer": representative["Manufacturer"],
        "ManufacturerModelName": representative["ManufacturerModelName"],
        "KVP": safe_float(representative["KVP"]),
        "ConvolutionKernel": representative["ConvolutionKernel"],
        "pixel_spacing_x": pixel_x,
        "pixel_spacing_y": pixel_y,
        "z_spacing_median": z_spacing,
        "SliceThickness": representative["SliceThickness"],
        "slice_thickness_mm": safe_float(representative["SliceThickness"]),
        "n_ct_slices": len(slices),
        "has_mask_dir": mask_dir.is_dir(),
        "mask_n_files": mask_n_files,
        "SeriesInstanceUID": representative["SeriesInstanceUID"],
        "series_path": str(series_dir),
    }

    return record, errors


# DICOM master validation
def validate_master(df, patient_keys):
    keys = ID_COLUMNS + ["Phase"]

    if df.duplicated(keys).any():
        duplicates = df[df.duplicated(keys, keep=False)]
        print(duplicates[keys + ["series_path"]].to_string(index=False))
        raise ValueError("DUPLICATE_PATIENT_PHASE_SERIES")

    if len(df) != EXPECTED_SERIES:
        raise ValueError(f"EXPECTED_{EXPECTED_SERIES}_SERIES_FOUND_{len(df)}")

    counts = df.groupby("Hospital")["Patient_ID"].nunique().to_dict()

    if counts != EXPECTED_HOSPITAL_COUNTS:
        raise ValueError(f"HOSPITAL_COUNT_MISMATCH: {counts}")

    actual_keys = set(map(tuple, df[ID_COLUMNS].drop_duplicates().to_numpy()))

    if actual_keys != patient_keys:
        raise ValueError("PATIENT_ID_MISMATCH")

    for (hospital, patient), group in df.groupby(ID_COLUMNS):
        if set(group["Phase"]) != set(PHASES):
            raise ValueError(f"INCOMPLETE_PHASES: {hospital}/{patient}")


# Main
def main():
    parser = argparse.ArgumentParser(description="Extract DICOM acquisition features.")
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be positive.")

    jobs, patient_keys = build_jobs(args.root)

    if not jobs:
        raise RuntimeError("NO_DICOM_SERIES")

    records, selected_errors = [], []

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i, ((hospital, patient, series_dir), (record, errors)) in enumerate(zip(jobs, executor.map(scan_series, jobs, chunksize=4)), 1):
            if record is not None:
                records.append(record)

                if errors:
                    selected_errors.append((hospital, patient, str(series_dir), errors))

            for error in errors:
                print(f"ERROR: {hospital} | {patient} | {series_dir.name} | {error}")

            if i % 100 == 0 or i == len(jobs):
                print(f"Processed series: {i}/{len(jobs)}")

    if selected_errors:
        raise RuntimeError("SELECTED_DICOM_SERIES_CONTAINS_ERRORS")

    df = pd.DataFrame(records, columns=MASTER_COLUMNS)
    df = df.sort_values(ID_COLUMNS + ["Phase"]).reset_index(drop=True)

    validate_master(df, patient_keys)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")

    print(f"\nPatients: {len(patient_keys)}")
    print(f"CT series: {len(df)}")
    print(df.groupby(["Hospital", "Phase"]).size().unstack(fill_value=0).to_string())
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
