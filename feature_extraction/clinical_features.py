import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "dataset" / "269_patients"
CLINICAL_PATH = DATA_ROOT / "clinical_data.csv"
OUTPUT_PATH = PROJECT_ROOT / "csv" / "clinical_master.csv"

ID_COLUMNS = ["Hospital", "Patient_ID"]
EXPECTED_PATIENTS = 269

EXPECTED_HOSPITAL_COUNTS = __import__("json").loads((__import__("pathlib").Path(__file__).resolve().parents[1] / "cohort_private.json").read_text(encoding="utf-8"))

# CT tumor size aliases
CT_SIZE_ALIASES = {
    "종양크기영상CM",
    "TUMORSIZEIMAGECM",
}

# Clinical column mapping
COLUMN_RENAME = {
    "ID": "Patient_ID",
    "Surgery_method": "Surgery_Method",
    "Liver_cancer_imaging_pattern": "Liver_Cancer_Imaging_Pattern",
    "Macrovascular_invasion_1": "Macrovascular_Invasion",
    "Bileduct_invasion": "Bileduct_Invasion",
    "Adjacentorgan_invasion": "Adjacentorgan_Invasion",
    "Tumor_grade_ES": "Tumor_Grade_ES",
    "Size_pathology": "Tumor_Size_Pathology",
    "Microvascular_invasion": "MVI",
    "LC_status": "LC_Status",
    "Total_bilirubin": "Total_Bilirubin",
    "platelet": "Platelet",
    "FIB4_index": "FIB4",
    "Recurrence_N": "Recurrence",
    "Recurrence_period_M": "Recurrence_Period_Months",
    "임상비고": "Clinical_Notes",
}

# Clinical master columns
CLINICAL_COLUMNS = [
    # Patient identifiers
    "Hospital",
    "Patient_ID",

    # Demographics
    "Sex",
    "Age",
    "BMI",

    # Preoperative CT
    "Tumor_Size_CT",
    "Liver_Cancer_Imaging_Pattern",
    "Macrovascular_Invasion",
    "Bileduct_Invasion",
    "Adjacentorgan_Invasion",

    # Liver disease
    "LC_Status",

    # Laboratory tests
    "AFP",
    "Total_Bilirubin",
    "AST",
    "ALT",
    "Albumin",
    "Platelet",
    "Cr",

    # Liver function and fibrosis indices
    "FIB4",
    "APRI",
    "ALBI",

    # Surgery and pathology
    "Surgery_Method",
    "Tumor_Grade_ES",
    "Tumor_Size_Pathology",
    "TNM_2",
    "MVI",

    # Follow-up and outcomes
    "Recurrence",
    "Recurrence_Period_Months",
    "6M",
    "1Y",
    "2Y",
    "3Y",
    "4Y",
    "5Y",

    # Clinical review
    "Clinical_Notes",
]

NUMERIC_COLUMNS = [col for col in CLINICAL_COLUMNS if col not in ID_COLUMNS + ["Clinical_Notes"]]


# Clinical data loading
def load_clinical_data(path):
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, low_memory=False)
    df.columns = df.columns.str.strip()
    df = df.rename(columns=COLUMN_RENAME)

    if df.columns.duplicated().any():
        raise ValueError("DUPLICATE_CLINICAL_COLUMNS")

    if not set(ID_COLUMNS).issubset(df.columns):
        raise ValueError("MISSING_PATIENT_IDENTIFIERS")

    for col in ID_COLUMNS:
        df[col] = df[col].fillna("").str.strip()

    if (df[ID_COLUMNS] == "").any().any():
        raise ValueError("EMPTY_PATIENT_IDENTIFIER")

    return df.sort_values(ID_COLUMNS).reset_index(drop=True)


# Patient validation
def validate_patients(df):
    if df.duplicated(ID_COLUMNS).any():
        raise ValueError("DUPLICATE_PATIENT_IDS")

    if len(df) != EXPECTED_PATIENTS:
        raise ValueError(f"EXPECTED_{EXPECTED_PATIENTS}_PATIENTS_FOUND_{len(df)}")

    counts = df.groupby("Hospital")["Patient_ID"].nunique().to_dict()

    if counts != EXPECTED_HOSPITAL_COUNTS:
        raise ValueError(f"HOSPITAL_COUNT_MISMATCH: {counts}")


# CT tumor size extraction
def extract_tumor_size(json_path):
    with json_path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)

    values = []

    for component in data.get("component", []):
        code_obj = component.get("code", {})
        coding = code_obj.get("coding") or [{}]

        code = str(coding[0].get("code", "")).strip().upper()
        text = str(code_obj.get("text", "")).strip().upper()

        if code not in CT_SIZE_ALIASES and text not in CT_SIZE_ALIASES:
            continue

        value = component.get("valueString")

        if value is None or not str(value).strip():
            continue

        size = float(str(value).strip())

        if not np.isfinite(size) or size <= 0:
            raise ValueError(f"INVALID_CT_TUMOR_SIZE: {size}")

        values.append(size)

    return values


def extract_patient_tumor_size(patient_root):
    if not patient_root.is_dir():
        raise FileNotFoundError(patient_root)

    values = []

    for json_path in sorted(patient_root.rglob("*.json")):
        values.extend(extract_tumor_size(json_path))

    if not values:
        raise ValueError("CT_TUMOR_SIZE_NOT_FOUND")

    unique_sizes = sorted(set(values))

    if len(unique_sizes) != 1:
        raise ValueError(f"CONFLICTING_CT_TUMOR_SIZES: {unique_sizes}")

    return unique_sizes[0]


def extract_ct_sizes(clinical, data_root):
    records, errors = [], []

    for i, (_, row) in enumerate(clinical.iterrows(), 1):
        hospital, patient = row["Hospital"], row["Patient_ID"]

        print(f"[{i}/{len(clinical)}] {hospital} | {patient}")

        try:
            size = extract_patient_tumor_size(data_root / hospital / patient)
            records.append({"Hospital": hospital, "Patient_ID": patient, "Tumor_Size_CT": size})
        except Exception as e:
            errors.append((hospital, patient, str(e)))
            print(f"ERROR: {hospital} | {patient} | {e}")

    if errors:
        raise RuntimeError(f"CT tumor size extraction failed: {len(errors)} patients")

    return pd.DataFrame(records, columns=ID_COLUMNS + ["Tumor_Size_CT"])


# Numeric validation
def convert_numeric_columns(df):
    for col in NUMERIC_COLUMNS:
        original = df[col].astype("string").str.strip()
        converted = pd.to_numeric(original, errors="coerce")

        invalid = original.notna() & original.ne("") & converted.isna()

        if invalid.any():
            raise ValueError(f"INVALID_NUMERIC_VALUES: {col}")

        if np.isinf(converted.dropna().to_numpy(dtype=float)).any():
            raise ValueError(f"INFINITE_NUMERIC_VALUES: {col}")

        df[col] = converted

    return df


# Clinical master generation
def build_clinical_master(clinical, ct_sizes):
    validate_patients(clinical)
    validate_patients(ct_sizes)

    clinical_keys = set(map(tuple, clinical[ID_COLUMNS].to_numpy()))
    ct_keys = set(map(tuple, ct_sizes[ID_COLUMNS].to_numpy()))

    if clinical_keys != ct_keys:
        raise ValueError("CLINICAL_CT_PATIENT_ID_MISMATCH")

    if "Tumor_Size_CT" in clinical.columns:
        comparison = clinical[ID_COLUMNS + ["Tumor_Size_CT"]].merge(ct_sizes, on=ID_COLUMNS, validate="one_to_one", suffixes=("_Existing", "_Extracted"))

        existing = pd.to_numeric(comparison["Tumor_Size_CT_Existing"], errors="raise")
        extracted = comparison["Tumor_Size_CT_Extracted"]

        if not np.isclose(existing, extracted, atol=1e-6, rtol=0).all():
            raise ValueError("EXISTING_CT_SIZE_MISMATCH")

        clinical = clinical.drop(columns=["Tumor_Size_CT"])

    df = clinical.merge(ct_sizes, on=ID_COLUMNS, how="inner", validate="one_to_one")

    missing_columns = [col for col in CLINICAL_COLUMNS if col not in df.columns]

    if missing_columns:
        raise ValueError(f"MISSING_CLINICAL_COLUMNS: {missing_columns}")

    extra_columns = [col for col in df.columns if col not in CLINICAL_COLUMNS]

    df = convert_numeric_columns(df)
    df = df[CLINICAL_COLUMNS + extra_columns]
    df = df.sort_values(ID_COLUMNS).reset_index(drop=True)

    if not df["MVI"].isin([0, 1]).all():
        raise ValueError("INVALID_MVI_LABEL")

    df["MVI"] = df["MVI"].astype(int)

    validate_patients(df)

    return df


# Main
def main():
    parser = argparse.ArgumentParser(description="Build the clinical master including CT tumor size.")
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--clinical", type=Path, default=CLINICAL_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    clinical = load_clinical_data(args.clinical)
    validate_patients(clinical)

    ct_sizes = extract_ct_sizes(clinical, args.root)
    df = build_clinical_master(clinical, ct_sizes)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")

    print(f"\nPatients: {len(df)}")
    print(df.groupby("Hospital").agg(Patients=("Patient_ID", "nunique"), MVI_Positive=("MVI", "sum")).to_string())
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
