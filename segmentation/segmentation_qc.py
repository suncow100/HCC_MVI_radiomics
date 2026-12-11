import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from matplotlib.patches import Patch

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEGMENTATION_ROOT = PROJECT_ROOT / "outputs" / "segmentation"
MANIFEST_PATH = SEGMENTATION_ROOT / "liver_segmentation_manifest.csv"
OUTPUT_DIR = SEGMENTATION_ROOT / "qc"

PHASES = ["Artery", "Portal"]
ID_COLUMNS = ["Hospital", "Patient_ID"]
EXPECTED_PATIENTS = 269

WINDOW_CENTER = 70.0
WINDOW_WIDTH = 400.0
DPI = 200

LIVER_COLOR = "deepskyblue"
TUMOR_COLOR = "red"


# Image utilities
def same_geometry(a, b):
    return a.GetSize() == b.GetSize() and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4, rtol=0) and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-4, rtol=0) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-6, rtol=0)


def load_images(row):
    ct = sitk.ReadImage(str(row["CT_Path"]))
    tumor = sitk.ReadImage(str(row["Tumor_Path"]))
    liver = sitk.ReadImage(str(row["Liver_Path"]))

    if not same_geometry(ct, tumor) or not same_geometry(ct, liver):
        raise ValueError("IMAGE_GEOMETRY_MISMATCH")

    ct = sitk.DICOMOrient(ct, "LPS")
    tumor = sitk.DICOMOrient(tumor, "LPS")
    liver = sitk.DICOMOrient(liver, "LPS")

    ct_arr = sitk.GetArrayFromImage(ct).astype(np.float32)
    tumor_arr = sitk.GetArrayFromImage(tumor) > 0
    liver_arr = sitk.GetArrayFromImage(liver) > 0

    if not tumor_arr.any() or not liver_arr.any():
        raise ValueError("EMPTY_MASK")

    return ct_arr, tumor_arr, liver_arr, ct.GetSpacing()


# Manifest validation
def load_manifest(path):
    df = pd.read_csv(path, dtype=str).fillna("")

    required = ID_COLUMNS + ["Phase", "CT_Path", "Tumor_Path", "Liver_Path"]

    if not set(required).issubset(df.columns):
        raise ValueError("MISSING_SEGMENTATION_MANIFEST_COLUMNS")

    for col in required:
        df[col] = df[col].str.strip()

        if df[col].eq("").any():
            raise ValueError(f"EMPTY_MANIFEST_VALUE: {col}")

    if df.duplicated(ID_COLUMNS + ["Phase"]).any():
        raise ValueError("DUPLICATE_PATIENT_PHASE")

    if len(df[ID_COLUMNS].drop_duplicates()) != EXPECTED_PATIENTS:
        raise ValueError("PATIENT_COUNT_MISMATCH")

    for (hospital, patient), group in df.groupby(ID_COLUMNS):
        if set(group["Phase"]) != set(PHASES):
            raise ValueError(f"INCOMPLETE_PHASES: {hospital}/{patient}")

    return df.sort_values(ID_COLUMNS + ["Phase"]).reset_index(drop=True)


# Representative slices
def get_representative_slices(tumor):
    return {
        "Axial": int(np.argmax(tumor.sum(axis=(1, 2)))),
        "Coronal": int(np.argmax(tumor.sum(axis=(0, 2)))),
        "Sagittal": int(np.argmax(tumor.sum(axis=(0, 1)))),
    }


def get_slice(array, plane, index):
    if plane == "Axial":
        return array[index, :, :]

    if plane == "Coronal":
        return array[:, index, :]

    if plane == "Sagittal":
        return array[:, :, index]

    raise ValueError(f"UNKNOWN_PLANE: {plane}")


def get_aspect(plane, spacing):
    sx, sy, sz = spacing

    if plane == "Axial":
        return sy / sx

    if plane == "Coronal":
        return sz / sx

    if plane == "Sagittal":
        return sz / sy

    raise ValueError(f"UNKNOWN_PLANE: {plane}")


# Overlay visualization
def draw_ct(ax, image, aspect):
    vmin = WINDOW_CENTER - WINDOW_WIDTH / 2
    vmax = WINDOW_CENTER + WINDOW_WIDTH / 2

    ax.imshow(image, cmap="gray", vmin=vmin, vmax=vmax, aspect=aspect)
    ax.axis("off")


def draw_mask(ax, mask, color, alpha=0.25):
    if not mask.any():
        return

    rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
    rgba[..., :3] = matplotlib.colors.to_rgb(color)
    rgba[..., 3] = mask.astype(np.float32) * alpha

    ax.imshow(rgba, aspect=ax.get_aspect(), interpolation="nearest")

    if not mask.all():
        ax.contour(mask.astype(np.uint8), levels=[0.5], colors=[color], linewidths=1.0)


# Orthogonal overlay
def save_qc_overlay(row, images, output_path):
    ct, tumor, liver, spacing = images
    indices = get_representative_slices(tumor)

    fig, axes = plt.subplots(3, 3, figsize=(15, 15))

    try:
        for i, (plane, index) in enumerate(indices.items()):
            ct_slice = get_slice(ct, plane, index)
            tumor_slice = get_slice(tumor, plane, index)
            liver_slice = get_slice(liver, plane, index)
            aspect = get_aspect(plane, spacing)

            draw_ct(axes[i, 0], ct_slice, aspect)
            axes[i, 0].set_title(f"{plane}: Original CT")

            draw_ct(axes[i, 1], ct_slice, aspect)
            draw_mask(axes[i, 1], liver_slice, LIVER_COLOR)
            axes[i, 1].set_title(f"{plane}: Liver")

            draw_ct(axes[i, 2], ct_slice, aspect)
            draw_mask(axes[i, 2], liver_slice, LIVER_COLOR, alpha=0.12)
            draw_mask(axes[i, 2], tumor_slice, TUMOR_COLOR, alpha=0.45)
            axes[i, 2].set_title(f"{plane}: Liver and tumor")

        tumor_fraction = float(np.count_nonzero(tumor & liver) / tumor.sum())

        legend = [
            Patch(facecolor=LIVER_COLOR, alpha=0.4, label="Liver"),
            Patch(facecolor=TUMOR_COLOR, alpha=0.5, label="Tumor"),
        ]

        fig.legend(handles=legend, loc="lower center", ncol=2)
        fig.suptitle(f"{row['Hospital']} | {row['Patient_ID']} | {row['Phase']}\nTumor inside liver: {tumor_fraction:.3f}", fontsize=14)
        fig.tight_layout(rect=[0, 0.04, 1, 0.95])

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    finally:
        plt.close(fig)


# Axial contact sheet
def save_axial_contact_sheet(row, images, output_path):
    ct, tumor, liver, spacing = images

    occupied = np.where(liver.any(axis=(1, 2)))[0]
    indices = np.unique(np.linspace(occupied[0], occupied[-1], 16).astype(int))

    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    axes = axes.ravel()

    try:
        for ax in axes:
            ax.axis("off")

        for ax, z in zip(axes, indices):
            draw_ct(ax, ct[z], get_aspect("Axial", spacing))
            draw_mask(ax, liver[z], LIVER_COLOR, alpha=0.15)
            draw_mask(ax, tumor[z], TUMOR_COLOR, alpha=0.4)
            ax.set_title(f"Slice {z}")

        fig.suptitle(f"{row['Hospital']} | {row['Patient_ID']} | {row['Phase']}")
        fig.tight_layout(rect=[0, 0, 1, 0.97])

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    finally:
        plt.close(fig)


# Visual inspection images
def generate_review_images(row, output_dir):
    hospital, patient, phase = row["Hospital"], row["Patient_ID"], row["Phase"]

    out = output_dir / "overlays" / hospital / patient / phase
    overlay_path = out / "orthogonal_overlay.png"
    contact_path = out / "axial_contact_sheet.png"

    images = load_images(row)

    save_qc_overlay(row, images, overlay_path)
    save_axial_contact_sheet(row, images, contact_path)

    return {
        "Hospital": hospital,
        "Patient_ID": patient,
        "Phase": phase,
        "CT_Path": row["CT_Path"],
        "Tumor_Path": row["Tumor_Path"],
        "Liver_Path": row["Liver_Path"],
        "Overlay_Path": str(overlay_path),
        "Contact_Sheet_Path": str(contact_path),
        "Review_Status": "PENDING",
        "Reviewer": "",
        "Review_Date": "",
        "Review_Comment": "",
    }


# Main
def main():
    parser = argparse.ArgumentParser(description="Generate liver segmentation review images.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    review_path = args.out / "segmentation_review.csv"

    if review_path.exists():
        raise FileExistsError(f"Existing review file must be preserved: {review_path}")

    manifest = load_manifest(args.manifest)
    results, errors = [], []

    for i, (_, row) in enumerate(manifest.iterrows(), 1):
        hospital, patient, phase = row["Hospital"], row["Patient_ID"], row["Phase"]

        print(f"[{i}/{len(manifest)}] {hospital} | {patient} | {phase}")

        try:
            results.append(generate_review_images(row, args.out))
        except Exception as e:
            errors.append((hospital, patient, phase, str(e)))
            print(f"ERROR: {hospital} | {patient} | {phase} | {e}")

    if errors:
        raise RuntimeError(f"Review image generation failed: {len(errors)} series")

    args.out.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(review_path, index=False, encoding="utf-8-sig")

    print(f"\nCompleted review images: {len(results)}/{len(manifest)}")
    print(f"Saved: {review_path}")


if __name__ == "__main__":
    main()
