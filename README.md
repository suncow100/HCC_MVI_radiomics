<h1 align="center">
CT Radiomics for Microvascular Invasion Prediction in HCC
</h1>

<p align="center">
  <b>Intratumoral and Peritumoral Radiomics · Multicenter Study</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/PyRadiomics-Feature_Extraction-00897B">
  <img src="https://img.shields.io/badge/SimpleITK-Image_Processing-546E7A">
  <img src="https://img.shields.io/badge/scikit--learn-Machine_Learning-F7931E?logo=scikitlearn&logoColor=white">
  <img src="https://img.shields.io/badge/TotalSegmentator-Liver_Segmentation-607D8B">
</p>

---

## Overview

This repository provides a CT-based radiomics framework for the preoperative prediction of microvascular invasion (MVI) in hepatocellular carcinoma (HCC).

The study investigates the potential complementary value of peritumoral radiomics beyond conventional intratumoral radiomics, using multiphase contrast-enhanced CT and independent external validation.

The computational framework integrates medical image processing, liver segmentation, radiomics feature extraction, feature selection, and machine learning.

> **Publication status:** The associated manuscript has not yet been published. Detailed study results and manuscript figures are withheld at this stage.

## Research Pipeline

```mermaid
flowchart TD
    A["Contrast-enhanced CT"] --> B["CT Volume Reconstruction"]
    B --> C["Tumor Annotation"]
    B --> D["Liver Segmentation"]
    C --> E["Peritumoral Expansion"]
    D --> F["Liver-constrained ROI Generation"]
    E --> F
    F --> G["Radiomics Feature Extraction"]
    G --> H["Feature Selection"]
    H --> I["Machine Learning"]
    J["Clinical Features"] --> I
    I --> K["Repeated Nested Cross-validation"]
    K --> L["Independent External Validation"]
```

## Imaging and ROI Configuration

The framework uses arterial-phase (AP) and portal venous-phase (PVP) CT images.

Peritumoral regions are generated using a signed Maurer distance transform and constrained to the segmented liver, excluding the original tumor region.

| ROI | Description |
|---|---|
| Intra | Intratumoral region |
| Peri3 | 3-mm peritumoral region |
| Peri5 | 5-mm peritumoral region |
| Peri10 | 10-mm peritumoral region |

The peritumoral regions are cumulative and restricted to the liver parenchyma.

## Radiomics Feature Extraction

Radiomics features are extracted using PyRadiomics.

| Setting | Configuration |
|---|---|
| Image type | Original |
| Voxel spacing | 1 × 1 × 1 mm³ |
| Image interpolation | B-spline |
| Mask interpolation | Nearest neighbor |
| Bin width | 25 HU |

The extracted features include:

- Shape features
- First-order statistics
- Gray level co-occurrence matrix (GLCM)
- Gray level run length matrix (GLRLM)
- Gray level size zone matrix (GLSZM)
- Gray level dependence matrix (GLDM)
- Neighboring gray tone difference matrix (NGTDM)

## Feature Selection

```mermaid
flowchart LR
    A["Radiomics Features"] --> B["Zero-variance Filtering"]
    B --> C["mRMR"]
    C --> D["Z-score"]
    D --> E["LASSO"]
    E --> F["Correlation Filtering"]
    F --> G["Selected Features"]
```

Feature selection is performed within the corresponding training folds.

Intratumoral and peritumoral features are selected independently before integration. Highly correlated features are filtered based on local feature selection frequency.

## Machine Learning

The experimental framework evaluates 105 radiomics configurations across different CT phases, ROI combinations, and classifiers.

| Component | Configuration |
|---|---|
| CT phases | AP, PVP, AP + PVP |
| ROI configurations | Intra, Peri3, Peri5, Peri10, Intra + Peri3, Intra + Peri5, Intra + Peri10 |
| Classifiers | LR, RF, SVM, XGB, MLP |
| Internal validation | Repeated nested cross-validation |
| External validation | Independent institutional cohorts |

Clinical predictors can be incorporated after radiomics feature selection to evaluate their complementary predictive value.

## Repository Structure

```text
HCC_MVI_radiomics/
├── data_preparation/
│   └── volume_preparation.py
├── feature_extraction/
│   ├── clinical_features.py
│   ├── dicom_features.py
│   └── radiomics_features.py
├── segmentation/
│   ├── liver_segmentation.py
│   ├── segmentation_qc.py
│   └── peritumoral_roi.py
├── experiments/
│   ├── config.py
│   ├── feature_selection.py
│   ├── models.py
│   ├── evaluation.py
│   ├── radiomics_experiment.py
│   └── combined_experiment.py
├── dataset/
├── csv/
├── outputs/
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/suncow100/HCC_MVI_radiomics.git
cd HCC_MVI_radiomics
pip install -r requirements.txt
```

The original computational environment used Python 3.11.16 on Ubuntu 24.04.1 LTS.

A compatible PyTorch environment is required for TotalSegmentator. GPU acceleration is recommended for liver segmentation.

## Usage

The following commands describe the intended workflow when the required datasets are available.

### 1. Data Preparation

```bash
python feature_extraction/clinical_features.py
python feature_extraction/dicom_features.py
python data_preparation/volume_preparation.py
```

### 2. Liver Segmentation and Visual Inspection

```bash
python segmentation/liver_segmentation.py
python segmentation/segmentation_qc.py
```

Segmentation results must be visually reviewed before peritumoral ROI generation.

### 3. Peritumoral ROI and Radiomics Feature Extraction

```bash
python segmentation/peritumoral_roi.py
python feature_extraction/radiomics_features.py
```

### 4. Model Development and Validation

```bash
python experiments/radiomics_experiment.py
python experiments/combined_experiment.py
```

## Data Availability

Patient-level clinical data, CT images, segmentation masks, extracted feature tables, and experimental outputs are not publicly available due to institutional and ethical restrictions.

The `dataset/`, `csv/`, and `outputs/` directories are provided as structural placeholders. Their contents are excluded from version control.

## Code Availability

This repository contains a reorganized implementation of the principal computational methods used in the study.

Numerical equivalence between the reorganized implementation and the original experimental results has not been independently verified.

The framework is intended for research purposes and is not intended for clinical use.

## Publication

Detailed results, manuscript figures, author information, and citation details will be added following publication.

## Cohort Configuration

Institution-specific patient counts are stored in a local
`cohort_private.json` configuration file and are excluded
from version control.

Users must provide institution-specific counts appropriate
for their own dataset before running the pipeline.

The configuration file uses the following structure
(replace the placeholder values with actual patient counts):

```json
{
    "H01": 0,
    "H02": 0,
    "H03": 0,
    "H04": 0
}