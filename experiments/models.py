from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import PARAMETER_GRIDS, XGB_DEVICE
from feature_selection import lr_penalty


# Classifier construction
def make_model(family, variant, seed):
    params = PARAMETER_GRIDS[family][variant].copy()

    if family == "LR":
        clf = LogisticRegression(**params, **lr_penalty("l2"), solver="liblinear", class_weight=None, max_iter=5000, random_state=seed)

    elif family == "RF":
        clf = RandomForestClassifier(**params, n_estimators=150, max_features="sqrt", class_weight=None, n_jobs=1, random_state=seed)

    elif family == "SVM":
        clf = SVC(**params, kernel="rbf", gamma="scale", class_weight=None, probability=True, random_state=seed)

    elif family == "XGB":
        from xgboost import XGBClassifier

        clf = XGBClassifier(**params, n_estimators=150, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device=XGB_DEVICE, n_jobs=1, random_state=seed, eval_metric="logloss")

    elif family == "MLP":
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])

        clf = MLPClassifier(**params, solver="lbfgs", max_iter=10000, random_state=seed)

    else:
        raise ValueError(f"Unsupported classifier: {family}")

    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)
