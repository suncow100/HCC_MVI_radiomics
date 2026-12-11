from pathlib import Path

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = PROJECT_ROOT / "csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "experiments" / "radiomics"

RADIOMICS_CSV = CSV_DIR / "radiomics_master.csv"
CLINICAL_CSV = CSV_DIR / "clinical_master.csv"

ID_COLUMNS = ["Hospital", "Patient_ID"]
TARGET_COLUMN = "MVI"

DEVELOPMENT_HOSPITALS = ["H01", "H03"]
EXTERNAL_HOSPITALS = ["H02", "H04"]

EXPECTED_PATIENTS = 269
EXPECTED_DEVELOPMENT = 184
EXPECTED_EXTERNAL = 85
EXPECTED_FEATURES = 856

EXPECTED_HOSPITAL_COUNTS = __import__("json").loads((__import__("pathlib").Path(__file__).resolve().parents[1] / "cohort_private.json").read_text(encoding="utf-8"))

# CT phases
PHASES = {
    "AP": ["Artery"],
    "PVP": ["Portal"],
    "AP_PVP": ["Artery", "Portal"],
}

# ROI configurations
ROIS = {
    "Intra": ["Intra"],
    "Peri3": ["Peri3"],
    "Peri5": ["Peri5"],
    "Peri10": ["Peri10"],
    "Intra_Peri3": ["Intra", "Peri3"],
    "Intra_Peri5": ["Intra", "Peri5"],
    "Intra_Peri10": ["Intra", "Peri10"],
}

MODELS = ["LR", "RF", "SVM", "XGB", "MLP"]

# Cross-validation
OUTER_FOLDS = 5
OUTER_REPEATS = 3
INNER_FOLDS = 5
SELECTION_FOLDS = 5

SEED = 42
WORKERS = 3
XGB_DEVICE = "cpu"

# Feature selection
MRMR_K = 20
MRMR_BINS = 5
LASSO_C = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
CORRELATION_ABS_RHO = 0.90

# Evaluation
BOOTSTRAP_ITERATIONS = 2000

# Hyperparameter grids
PARAMETER_GRIDS = {
    "LR": [{"C": c} for c in [0.01, 0.03, 0.1, 0.3, 0.5, 0.7, 1.0, 3.0, 10.0]],
    "RF": [{"max_depth": d, "min_samples_leaf": leaf} for d in [2, 3, 5, 7] for leaf in [3, 5, 8]],
    "SVM": [{"C": c} for c in [0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 3.0, 10.0]],
    "XGB": [{"max_depth": d, "reg_lambda": reg} for d in [2, 3, 4] for reg in [1, 5, 10, 20]],
    "MLP": [{"hidden_layer_sizes": [width], "alpha": alpha} for width in [8, 16] for alpha in [0.01, 0.1, 1.0, 10.0]],
}
