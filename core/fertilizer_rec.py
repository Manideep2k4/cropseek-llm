"""
=============================================================================
FERTILIZER RECOMMENDATION SYSTEM — Production-Ready ML Pipeline
=============================================================================
Author  : Generated from notebook fertilizer_rec__1_.ipynb
Inputs  : Fertilizer Prediction.csv  (auto-downloaded if absent)
Outputs : models/fertilizer_model.pkl, models/encoders.pkl
Usage   :
  python fertilizer_recommendation.py            # train + evaluate + demo
  python fertilizer_recommendation.py --infer    # load saved model + predict
  python fertilizer_recommendation.py --api      # launch FastAPI server
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0.  CONFIG
# ─────────────────────────────────────────────────────────────────────────────
import argparse
import os
import sys
import warnings
warnings.filterwarnings("ignore")

CONFIG = {
    # ── paths ──────────────────────────────────────────────────────────────
    "DATA_PATH"       : "data/Fertilizer Prediction.csv",
    "DATA_URL"        : (
        "https://raw.githubusercontent.com/dsrscientist/"
        "dataset1/master/fertilizer.csv"
    ),
    "MODEL_DIR"       : "models",
    "MODEL_PATH"      : "models/fertilizer_model.pkl",
    "ENCODER_PATH"    : "models/encoders.pkl",
    "FEATURE_PATH"    : "models/feature_names.pkl",
    # ── model ──────────────────────────────────────────────────────────────
    "RANDOM_STATE"    : 42,
    "TEST_SIZE"       : 0.15,
    "VAL_SIZE"        : 0.15,
    "N_ESTIMATORS"    : 300,
    "MAX_DEPTH"       : None,
    "MIN_SAMPLES_LEAF": 2,
    # ── misc ───────────────────────────────────────────────────────────────
    "TOP_K"           : 3,
}

os.makedirs(CONFIG["MODEL_DIR"], exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import joblib
# import matplotlib
# matplotlib.use("Agg")          # non-interactive backend; change to "TkAgg" if you want pop-ups
# import matplotlib.pyplot as plt
import json
from pathlib import Path

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

# Optional XGBoost
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# Optional SHAP
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

# ─────────────────────────────────────────────────────────────────────────────
# 2.  CROP → NPK DEFAULT LOOKUP TABLE
# ─────────────────────────────────────────────────────────────────────────────
CROP_NPK_DEFAULTS: dict[str, list[int]] = {
    # Fruits
    "Apple"        : [70,  35,  70],
    "Banana"       : [200, 60, 200],
    "Ber"          : [50,  25,  50],
    "Citrus"       : [80,  40,  80],
    "Coconut"      : [50,  20,  60],
    "Grapes"       : [120, 60, 120],
    "Jackfruit"    : [75,  40,  75],
    "Lemon"        : [80,  40,  80],
    "Litchi"       : [80,  40,  80],
    "Mango"        : [100, 50, 100],
    "Orange"       : [80,  40,  80],
    "Papaya"       : [100, 50, 100],
    "Peach"        : [70,  35,  70],
    "Pear"         : [70,  35,  70],
    "Pineapple"    : [120, 60, 120],
    "Plum"         : [70,  35,  70],
    "Pomegranate"  : [90,  45,  90],
    "Sapota"       : [100, 50, 100],
    "Watermelon"   : [80,  40,  80],
    # Cereals
    "Bajra"        : [60,  30,  30],
    "Barley"       : [80,  40,  40],
    "Jowar"        : [80,  40,  40],
    "Maize"        : [150, 60,  60],
    "Rice"         : [100, 50,  50],
    "Ragi"         : [50,  25,  25],
    "Millets"      : [50,  25,  25],
    "Wheat"        : [120, 60,  40],
    # Pulses
    "Arhar"        : [20,  50,  20],
    "Blackgram"    : [20,  40,  20],
    "Cowpea"       : [20,  40,  20],
    "Gram"         : [20,  50,  20],
    "Guar"         : [20,  40,  20],
    "Horsegram"    : [20,  40,  20],
    "Lentil"       : [20,  40,  20],
    "Moong"        : [15,  40,  20],
    "Moth"         : [20,  40,  20],
    "Peas"         : [25,  50,  25],
    "Rajma"        : [25,  50,  25],
    "Urad"         : [20,  40,  20],
    # Oilseeds
    "Castor"       : [80,  40,  40],
    "Groundnut"    : [20,  60,  40],
    "Linseed"      : [40,  30,  20],
    "Mustard"      : [80,  40,  40],
    "Safflower"    : [60,  40,  40],
    "Sesame"       : [40,  20,  20],
    "Soybean"      : [30,  60,  40],
    "Sunflower"    : [60,  60,  40],
    # Vegetables
    "Ash Gourd"    : [100, 50,  50],
    "Beans"        : [25,  50,  25],
    "Beetroot"     : [100, 50,  50],
    "Okra"         : [100, 50,  50],
    "Bitter Gourd" : [100, 50,  50],
    "Bottle Gourd" : [100, 50,  50],
    "Brinjal"      : [120, 60,  60],
    "Cabbage"      : [150, 60,  60],
    "Carrot"       : [100, 50,  50],
    "Cauliflower"  : [150, 60,  60],
    "Cucumber"     : [100, 50,  50],
    "Drumstick"    : [100, 50,  50],
    "Onion"        : [100, 50,  50],
    "Potato"       : [150, 80, 100],
    "Pumpkin"      : [100, 50,  50],
    "Radish"       : [80,  40,  40],
    "Snake Gourd"  : [100, 50,  50],
    "Sweet Potato" : [80,  40,  60],
    "Tapioca"      : [80,  40,  60],
    "Tomato"       : [120, 60,  60],
    "Turnip"       : [80,  40,  40],
    "Yam"          : [80,  40,  60],
    # Spices
    "Black Pepper" : [50,  25,  50],
    "Cardamom"     : [75,  40,  75],
    "Coriander"    : [60,  30,  30],
    "Chilli"       : [100, 50,  50],
    "Ginger"       : [80,  40,  60],
    "Garlic"       : [100, 50,  50],
    "Turmeric"     : [80,  40,  60],
    # Cash crops
    "Cotton"       : [150, 60,  60],
    "Jute"         : [60,  30,  30],
    "Sugarcane"    : [150, 60,  60],
    "Tobacco"      : [80,  40,  40],
    # Plantation
    "Arecanut"     : [100, 40, 140],
    "Cashew"       : [100, 50, 100],
    "Coffee"       : [100, 50,  50],
    "Rubber"       : [80,  40,  40],
    "Tea"          : [120, 60,  60],
    # Fallback
    "Default"      : [80,  40,  40],
}

# ─────────────────────────────────────────────────────────────────────────────
# 3.  PREPROCESSING UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def normalize_crop(name: str) -> str:
    """Title-case crop name for consistent key lookup."""
    return name.strip().title()


def get_npk_from_crop(crop_name: str) -> list[int]:
    """Return [N, P, K] defaults for a crop, falling back to 'Default'."""
    key = normalize_crop(crop_name)
    return CROP_NPK_DEFAULTS.get(key, CROP_NPK_DEFAULTS["Default"])


# ── Expected column names (normalised) ────────────────────────────────────────
CANONICAL_COLS = {
    # raw name variants → canonical
    "temparature"     : "Temperature",
    "temperature"     : "Temperature",
    "humidity "       : "Humidity",
    "humidity"        : "Humidity",
    "moisture"        : "Moisture",
    "soil type"       : "Soil Type",
    "crop type"       : "Crop Type",
    "nitrogen"        : "Nitrogen",
    "potassium"       : "Potassium",
    "phosphorous"     : "Phosphorous",
    "fertilizer name" : "Fertilizer Name",
}

NUMERICAL_FEATURES = ["Temperature", "Humidity", "Moisture",
                       "Nitrogen", "Potassium", "Phosphorous"]
CATEGORICAL_FEATURES = ["Soil Type", "Crop Type"]
TARGET = "Fertilizer Name"


def load_data(path: str) -> pd.DataFrame:
    """Load CSV; auto-download a public fallback if file is missing."""
    if not Path(path).exists():
        print(f"[INFO] '{path}' not found — attempting download …")
        try:
            import urllib.request
            urllib.request.urlretrieve(CONFIG["DATA_URL"], path)
            print(f"[INFO] Downloaded to '{path}'")
        except Exception as exc:
            raise FileNotFoundError(
                f"Dataset not found at '{path}' and download failed: {exc}"
            ) from exc
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names, drop dupes/nulls, fix dtypes."""
    df = df.copy()
    df.columns = [CANONICAL_COLS.get(c.strip().lower(), c.strip()) for c in df.columns]

    required = NUMERICAL_FEATURES + CATEGORICAL_FEATURES + [TARGET]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}\nFound: {list(df.columns)}")

    df.drop_duplicates(inplace=True)
    df.dropna(subset=required, inplace=True)

    # Strip whitespace from categoricals
    for col in CATEGORICAL_FEATURES + [TARGET]:
        df[col] = df[col].astype(str).str.strip().str.title()

    # Clip numerical features to physically sensible ranges
    clip_bounds = {
        "Temperature"  : (0,   60),
        "Humidity"     : (0,  100),
        "Moisture"     : (0,  100),
        "Nitrogen"     : (0,  300),
        "Phosphorous"  : (0,  300),
        "Potassium"    : (0,  300),
    }
    for col, (lo, hi) in clip_bounds.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)

    print(f"[INFO] Clean data shape: {df.shape}")
    print(f"[INFO] Target classes  : {sorted(df[TARGET].unique())}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4.  ENCODING & SPLITTING
# ─────────────────────────────────────────────────────────────────────────────

class Encoders:
    """Holds fitted LabelEncoders for all categorical columns + target."""
    def __init__(self):
        self.soil  = LabelEncoder()
        self.crop  = LabelEncoder()
        self.fert  = LabelEncoder()
        self.scaler = StandardScaler()

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["Soil Type"]        = self.soil.fit_transform(df["Soil Type"])
        df["Crop Type"]        = self.crop.fit_transform(df["Crop Type"])
        df[TARGET]             = self.fert.fit_transform(df[TARGET])
        df[NUMERICAL_FEATURES] = self.scaler.fit_transform(df[NUMERICAL_FEATURES])
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Handle unseen labels gracefully
        def safe_transform(le, col_series):
            known = set(le.classes_)
            return col_series.map(lambda v: le.transform([v])[0] if v in known else 0)

        df["Soil Type"]        = safe_transform(self.soil, df["Soil Type"])
        df["Crop Type"]        = safe_transform(self.crop, df["Crop Type"])
        df[NUMERICAL_FEATURES] = self.scaler.transform(df[NUMERICAL_FEATURES])
        return df

    def save(self, path: str):
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "Encoders":
        return joblib.load(path)


def split_data(df: pd.DataFrame, encoders: Encoders):
    """
    Returns (X_train, X_val, X_test, y_train, y_val, y_test, feature_names).
    Encoding is applied here so splits never leak validation/test info.
    """
    # Encode
    df_enc = encoders.fit_transform(df)

    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    X = df_enc[feature_cols].values
    y = df_enc[TARGET].values

    # 70 / 15 / 15 stratified split
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y,
        test_size=CONFIG["TEST_SIZE"],
        random_state=CONFIG["RANDOM_STATE"],
        stratify=y,
    )
    val_ratio = CONFIG["VAL_SIZE"] / (1 - CONFIG["TEST_SIZE"])
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp,
        test_size=val_ratio,
        random_state=CONFIG["RANDOM_STATE"],
        stratify=y_tmp,
    )

    print(f"[INFO] Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test, feature_cols


# ─────────────────────────────────────────────────────────────────────────────
# 5.  MODEL TRAINING WITH HYPERPARAMETER TUNING
# ─────────────────────────────────────────────────────────────────────────────

def _build_rf():
    return RandomForestClassifier(
        n_estimators=CONFIG["N_ESTIMATORS"],
        min_samples_leaf=CONFIG["MIN_SAMPLES_LEAF"],
        random_state=CONFIG["RANDOM_STATE"],
        n_jobs=-1,
        class_weight="balanced",
    )


def _build_gb():
    return GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        random_state=CONFIG["RANDOM_STATE"],
    )


def _build_xgb(n_classes: int):
    return XGBClassifier(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=6,
        use_label_encoder=False,
        eval_metric="mlogloss",
        objective="multi:softprob",
        num_class=n_classes,
        random_state=CONFIG["RANDOM_STATE"],
        n_jobs=-1,
    )


def tune_random_forest(X_train, y_train) -> RandomForestClassifier:
    """RandomizedSearchCV over RF hyperparameters."""
    param_dist = {
        "n_estimators"     : [100, 200, 300, 500],
        "max_depth"        : [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf" : [1, 2, 4],
        "max_features"     : ["sqrt", "log2", None],
    }
    rf = RandomForestClassifier(
        random_state=CONFIG["RANDOM_STATE"],
        n_jobs=-1,
        class_weight="balanced",
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=CONFIG["RANDOM_STATE"])
    search = RandomizedSearchCV(
        rf, param_dist,
        n_iter=20,
        cv=cv,
        scoring="f1_weighted",
        n_jobs=-1,
        random_state=CONFIG["RANDOM_STATE"],
        verbose=0,
    )
    search.fit(X_train, y_train)
    print(f"[INFO] Best RF params : {search.best_params_}")
    print(f"[INFO] Best CV F1     : {search.best_score_:.4f}")
    return search.best_estimator_


def train_best_model(X_train, y_train, X_val, y_val, n_classes: int):
    """Train RF (tuned) + GBM (+ XGBoost if available), return best on val."""
    candidates = {}

    print("\n[TRAIN] Tuning Random Forest …")
    rf = tune_random_forest(X_train, y_train)
    candidates["RandomForest"] = rf

    print("[TRAIN] Training Gradient Boosting …")
    gb = _build_gb()
    gb.fit(X_train, y_train)
    candidates["GradientBoosting"] = gb

    if HAS_XGB:
        print("[TRAIN] Training XGBoost …")
        xgb = _build_xgb(n_classes)
        xgb.fit(X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False)
        candidates["XGBoost"] = xgb

    # Pick best on validation F1
    best_name, best_model, best_f1 = None, None, -1.0
    for name, model in candidates.items():
        preds = model.predict(X_val)
        f1 = f1_score(y_val, preds, average="weighted")
        print(f"  {name:<22} val-F1 = {f1:.4f}")
        if f1 > best_f1:
            best_f1, best_name, best_model = f1, name, model

    print(f"\n[INFO] Best model: {best_name} (val-F1={best_f1:.4f})")
    return best_model, best_name

def evaluate(model, X_test, y_test, encoders: Encoders):
    """Evaluation without plotting (production-safe)"""

    y_pred = model.predict(X_test)

    acc    = accuracy_score(y_test, y_pred)
    f1_w   = f1_score(y_test, y_pred, average="weighted")
    f1_mac = f1_score(y_test, y_pred, average="macro")

    class_names = encoders.fert.classes_

    print("\n" + "═" * 60)
    print(f"  TEST ACCURACY  : {acc:.4f}")
    print(f"  WEIGHTED F1    : {f1_w:.4f}")
    print(f"  MACRO F1       : {f1_mac:.4f}")
    print("═" * 60)
    print(classification_report(y_test, y_pred, target_names=class_names))

    return {
        "accuracy": acc,
        "f1_weighted": f1_w,
        "f1_macro": f1_mac
    }
# # ─────────────────────────────────────────────────────────────────────────────
# # 6.  EVALUATION
# # ─────────────────────────────────────────────────────────────────────────────

# def evaluate(model, X_test, y_test, encoders: Encoders, save_dir: str = CONFIG["MODEL_DIR"]):
#     """Full evaluation: accuracy, F1, confusion matrix, classification report."""
#     y_pred = model.predict(X_test)
#     acc    = accuracy_score(y_test, y_pred)
#     f1_w   = f1_score(y_test, y_pred, average="weighted")
#     f1_mac = f1_score(y_test, y_pred, average="macro")

#     class_names = encoders.fert.classes_

#     print("\n" + "═" * 60)
#     print(f"  TEST ACCURACY  : {acc:.4f}")
#     print(f"  WEIGHTED F1    : {f1_w:.4f}")
#     print(f"  MACRO F1       : {f1_mac:.4f}")
#     print("═" * 60)
#     print(classification_report(y_test, y_pred, target_names=class_names))

#     # Confusion matrix
#     cm = confusion_matrix(y_test, y_pred)
#     fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names) - 1)))
#     disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
#     disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
#     ax.set_title("Confusion Matrix — Test Set")
#     plt.tight_layout()
#     cm_path = os.path.join(save_dir, "confusion_matrix.png")
#     plt.savefig(cm_path, dpi=120)
#     plt.close()
#     print(f"[INFO] Confusion matrix saved → {cm_path}")

#     return {"accuracy": acc, "f1_weighted": f1_w, "f1_macro": f1_mac}


# # ─────────────────────────────────────────────────────────────────────────────
# # 7.  FEATURE IMPORTANCE & SHAP
# # ─────────────────────────────────────────────────────────────────────────────

# def plot_feature_importance(model, feature_names: list[str], save_dir: str = CONFIG["MODEL_DIR"]):
#     if not hasattr(model, "feature_importances_"):
#         print("[WARN] Model has no feature_importances_ — skipping plot.")
#         return

#     importances = model.feature_importances_
#     idx = np.argsort(importances)[::-1]
#     sorted_names = [feature_names[i] for i in idx]
#     sorted_imp   = importances[idx]

#     fig, ax = plt.subplots(figsize=(8, 5))
#     bars = ax.barh(sorted_names[::-1], sorted_imp[::-1], color="steelblue")
#     ax.set_xlabel("Importance")
#     ax.set_title("Feature Importances")
#     for bar, val in zip(bars, sorted_imp[::-1]):
#         ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
#                 f"{val:.3f}", va="center", fontsize=9)
#     plt.tight_layout()
#     imp_path = os.path.join(save_dir, "feature_importance.png")
#     plt.savefig(imp_path, dpi=120)
#     plt.close()
#     print(f"[INFO] Feature importance saved → {imp_path}")

#     print("\n[INFO] Feature Importances:")
#     for name, imp in zip(sorted_names, sorted_imp):
#         print(f"  {name:<20}: {imp:.4f}")


# def shap_explain(model, X_train, feature_names: list[str], save_dir: str = CONFIG["MODEL_DIR"]):
#     if not HAS_SHAP:
#         print("[INFO] SHAP not installed — skipping explainability (pip install shap).")
#         return
#     print("[INFO] Running SHAP explainer …")
#     try:
#         explainer = shap.TreeExplainer(model)
#         shap_values = explainer.shap_values(X_train[:200])   # sample for speed
#         # For multi-class, shap_values is a list; pick class 0 for summary
#         sv = shap_values[0] if isinstance(shap_values, list) else shap_values
#         fig, ax = plt.subplots(figsize=(8, 5))
#         shap.summary_plot(sv, X_train[:200], feature_names=feature_names, show=False)
#         shap_path = os.path.join(save_dir, "shap_summary.png")
#         plt.tight_layout()
#         plt.savefig(shap_path, dpi=120)
#         plt.close()
#         print(f"[INFO] SHAP summary saved → {shap_path}")
#     except Exception as exc:
#         print(f"[WARN] SHAP failed: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  SAVE / LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────

def save_model(model, encoders: Encoders, feature_names: list[str]):
    joblib.dump(model,        CONFIG["MODEL_PATH"])
    encoders.save(            CONFIG["ENCODER_PATH"])
    joblib.dump(feature_names, CONFIG["FEATURE_PATH"])
    print(f"[INFO] Model saved   → {CONFIG['MODEL_PATH']}")
    print(f"[INFO] Encoders saved→ {CONFIG['ENCODER_PATH']}")


def load_model():
    model         = joblib.load(CONFIG["MODEL_PATH"])
    encoders      = Encoders.load(CONFIG["ENCODER_PATH"])
    feature_names = joblib.load(CONFIG["FEATURE_PATH"])
    print("[INFO] Model + encoders loaded from disk.")
    return model, encoders, feature_names


# ─────────────────────────────────────────────────────────────────────────────
# 9.  RULE-BASED OVERRIDE (agronomic heuristics)
# ─────────────────────────────────────────────────────────────────────────────

def rule_based_fertilizer(n: float, p: float, k: float) -> str | None:
    """
    Simple NPK-deficiency rule. Returns a fertilizer name string, or None
    to fall through to the ML model.
    """
    if n < 40:
        return "Urea"
    if p < 30:
        return "DAP"
    if k < 30:
        return "MOP"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# 10.  INFERENCE ENGINE
# ─────────────────────────────────────────────────────────────────────────────

# Soil types known to the training data (adjust if your CSV differs)
KNOWN_SOIL_TYPES = [
    "Black", "Clayey", "Loamy", "Red", "Sandy"
]

FEATURE_ORDER = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def _validate_input(
    temperature: float, humidity: float, moisture: float,
    nitrogen: float, phosphorous: float, potassium: float,
    soil_type: str, crop_type: str,
) -> None:

    errors = []

    # ── numerical checks ─────────────────────────────
    if not (0 <= temperature <= 60):
        errors.append(f"Temperature {temperature} out of range [0, 60]")

    if not (0 <= humidity <= 100):
        errors.append(f"Humidity {humidity} out of range [0, 100]")

    if not (0 <= moisture <= 100):
        errors.append(f"Moisture {moisture} out of range [0, 100]")

    for name, val in [
        ("Nitrogen", nitrogen),
        ("Phosphorous", phosphorous),
        ("Potassium", potassium)
    ]:
        if not (0 <= val <= 300):
            errors.append(f"{name} {val} out of range [0, 300]")

    # ── soil validation ─────────────────────────────
    if soil_type not in KNOWN_SOIL_TYPES:
        errors.append(
            f"Invalid soil type '{soil_type}'. Allowed: {KNOWN_SOIL_TYPES}"
        )

    # ── crop validation (basic check) ───────────────
    if not isinstance(crop_type, str) or len(crop_type.strip()) == 0:
        errors.append("Invalid crop type")

    # ── final check ─────────────────────────────────
    if errors:
        raise ValueError("Input validation failed:\n  " + "\n  ".join(errors))

def predict(
    model,
    encoders: Encoders,
    feature_names: list[str],
    *,
    temperature : float = 25.0,
    humidity    : float = 60.0,
    moisture    : float = 50.0,
    nitrogen    : float = 80.0,
    phosphorous : float = 40.0,
    potassium   : float = 40.0,
    soil_type   : str   = "Loamy",
    crop_type   : str   = "Wheat",
    top_k       : int   = CONFIG["TOP_K"],
) -> dict:
    """
    Predict fertilizer recommendation (LLM + API ready)
    """

    try:
        # ── validate ─────────────────────────────────────────────
        soil_type = soil_type.strip().title()
        crop_type = normalize_crop(crop_type)

        _validate_input(
            temperature, humidity, moisture,
            nitrogen, phosphorous, potassium,
            soil_type, crop_type
        )

        # ── rule-based override ──────────────────────────────────
        rule = rule_based_fertilizer(nitrogen, phosphorous, potassium)

        # ── build feature row ────────────────────────────────────
        raw_row = pd.DataFrame([{
            "Temperature": temperature,
            "Humidity": humidity,
            "Moisture": moisture,
            "Nitrogen": nitrogen,
            "Potassium": potassium,
            "Phosphorous": phosphorous,
            "Soil Type": soil_type,
            "Crop Type": crop_type,
        }])

        enc_row = encoders.transform(raw_row)
        X_row   = enc_row[feature_names].values

        # ── ML prediction ────────────────────────────────────────
        if hasattr(model, "predict_proba"):
            probs    = model.predict_proba(X_row)[0]
            top_idx  = np.argsort(probs)[::-1][:top_k]
            top_recs = [
                (encoders.fert.classes_[i], float(probs[i]))
                for i in top_idx
            ]
            ml_rec  = top_recs[0][0]
            ml_conf = top_recs[0][1]
        else:
            ml_rec  = encoders.fert.classes_[model.predict(X_row)[0]]
            ml_conf = 1.0
            top_recs = [(ml_rec, ml_conf)]

        # ── apply rule override ─────────────────────────────────
        if rule:
            recommendation = rule
            confidence     = 1.0
            rule_applied   = True
        else:
            recommendation = ml_rec
            confidence     = ml_conf
            rule_applied   = False

        # ── final output (LLM-ready) ─────────────────────────────
        return {
            "type": "fertilizer_recommendation",
            "success": True,
            "primary_fertilizer": recommendation,
            "confidence": round(confidence, 4),
            "rule_applied": rule_applied,
            "explanation": (
                f"Recommended {recommendation} based on "
                f"soil nutrients, crop type, and moisture conditions."
            ),
            "top_recommendations": [
                {"fertilizer": name, "probability": round(prob, 4)}
                for name, prob in top_recs
            ],
            "input_summary": {
                "temperature": temperature,
                "humidity": humidity,
                "moisture": moisture,
                "nitrogen": nitrogen,
                "phosphorous": phosphorous,
                "potassium": potassium,
                "soil_type": soil_type,
                "crop_type": crop_type,
            },
        }

    except Exception as e:
        return {
            "type": "fertilizer_recommendation",
            "success": False,
            "message": "Prediction failed",
            "error": str(e)
        }

def predict_from_crop_name(
    model,
    encoders: Encoders,
    feature_names: list[str],
    crop_name: str,
    soil_type: str = "Loamy",
) -> dict:
    """
    Convenience wrapper: look up NPK from crop name, use defaults for
    temperature / humidity / moisture / pH, then call predict().
    """
    n, p, k = get_npk_from_crop(crop_name)
    return predict(
        model, encoders, feature_names,
        temperature=25.0, humidity=60.0, moisture=50.0,
        nitrogen=float(n), phosphorous=float(p), potassium=float(k),
        soil_type=soil_type,
        crop_type=crop_name,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 11.  OPTIONAL FASTAPI ENDPOINT
# ─────────────────────────────────────────────────────────────────────────────

def launch_api():
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel, Field
        import uvicorn
    except ImportError:
        print("[ERROR] FastAPI / uvicorn not installed. Run:  pip install fastapi uvicorn")
        sys.exit(1)

    model, encoders, feature_names = load_model()
    app = FastAPI(title="Fertilizer Recommendation API", version="1.0")

    class FertRequest(BaseModel):
        temperature : float = Field(25.0, ge=0,   le=60)
        humidity    : float = Field(60.0, ge=0,   le=100)
        moisture    : float = Field(50.0, ge=0,   le=100)
        nitrogen    : float = Field(80.0, ge=0,   le=300)
        phosphorous : float = Field(40.0, ge=0,   le=300)
        potassium   : float = Field(40.0, ge=0,   le=300)
        soil_type   : str   = "Loamy"
        crop_type   : str   = "Wheat"
        top_k       : int   = Field(3,    ge=1,   le=10)

    class CropRequest(BaseModel):
        crop_name  : str = "Rice"
        soil_type  : str = "Loamy"

    @app.post("/predict")
    def api_predict(req: FertRequest):
        try:
            return predict(
                model, encoders, feature_names,
                temperature=req.temperature, humidity=req.humidity,
                moisture=req.moisture, nitrogen=req.nitrogen,
                phosphorous=req.phosphorous, potassium=req.potassium,
                soil_type=req.soil_type, crop_type=req.crop_type,
                top_k=req.top_k,
            )
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

    @app.post("/predict_crop")
    def api_predict_crop(req: CropRequest):
        return predict_from_crop_name(
            model, encoders, feature_names,
            crop_name=req.crop_name, soil_type=req.soil_type,
        )

    @app.get("/health")
    def health():
        return {"status": "ok"}

    print("[API] Starting server at http://0.0.0.0:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)


# ─────────────────────────────────────────────────────────────────────────────
# 12.  MAIN  (train + evaluate + demo)
# ─────────────────────────────────────────────────────────────────────────────

def train_pipeline():
    print("\n" + "═" * 60)
    print("  FERTILIZER RECOMMENDATION — TRAINING PIPELINE")
    print("═" * 60)

    # ── Load & clean ──────────────────────────────────────────────────────
    raw_df   = load_data(CONFIG["DATA_PATH"])
    clean_df = clean_data(raw_df)

    # ── Encode + split ────────────────────────────────────────────────────
    encoders = Encoders()
    X_train, X_val, X_test, y_train, y_val, y_test, feat_names = split_data(
        clean_df, encoders
    )
    n_classes = len(encoders.fert.classes_)

    # ── Train ─────────────────────────────────────────────────────────────
    model, model_name = train_best_model(
        X_train, y_train, X_val, y_val, n_classes
    )

    # ── Evaluate ──────────────────────────────────────────────────────────
    metrics = evaluate(model, X_test, y_test, encoders)

    # # ── Visualise ─────────────────────────────────────────────────────────
    # plot_feature_importance(model, feat_names)
    # shap_explain(model, X_train, feat_names)

    # ── Save ──────────────────────────────────────────────────────────────
    save_model(model, encoders, feat_names)

    # ── Save metrics JSON ─────────────────────────────────────────────────
    metrics["model"] = model_name
    metrics_path = os.path.join(CONFIG["MODEL_DIR"], "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[INFO] Metrics saved → {metrics_path}")

    return model, encoders, feat_names


def demo(model, encoders, feature_names):
    print("\n" + "═" * 60)
    print("  INFERENCE DEMO")
    print("═" * 60)

    # ── Demo 1: NPK + environmental inputs ───────────────────────────────
    print("\n[DEMO 1] NPK + soil + weather inputs")
    result = predict(
        model, encoders, feature_names,
        temperature=26, humidity=52, moisture=38,
        nitrogen=90, phosphorous=40, potassium=40,
        soil_type="Loamy", crop_type="Wheat",
    )
    _print_result(result)

    # ── Demo 2: Crop-name only ────────────────────────────────────────────
    print("\n[DEMO 2] Crop-name only (Rice, Sandy soil)")
    result2 = predict_from_crop_name(
        model, encoders, feature_names,
        crop_name="Rice", soil_type="Sandy",
    )
    _print_result(result2)

    # ── Demo 3: Low Nitrogen (should trigger rule) ────────────────────────
    print("\n[DEMO 3] Low Nitrogen → rule-based override")
    result3 = predict(
        model, encoders, feature_names,
        temperature=30, humidity=65, moisture=45,
        nitrogen=20, phosphorous=60, potassium=60,
        soil_type="Black", crop_type="Cotton",
    )
    _print_result(result3)

def _print_result(result: dict):
    print(f"  ✔  Recommendation : {result['primary_fertilizer']}")
    print(f"     Confidence     : {result['confidence']:.1%}")
    print(f"     Rule applied   : {result['rule_applied']}")
    print("     Top-K options  :")

    for r in result["top_recommendations"]:
        name = r["fertilizer"]
        prob = r["probability"]
        bar = "█" * int(prob * 20)
        print(f"       {name:<25} {prob:.1%}  {bar}")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fertilizer Recommendation System")
    parser.add_argument("--infer", action="store_true",
                        help="Skip training; load saved model and run demo")
    parser.add_argument("--api",   action="store_true",
                        help="Launch FastAPI inference server")
    args = parser.parse_args()

    if args.api:
        launch_api()
    elif args.infer:
        model, encoders, feature_names = load_model()
        demo(model, encoders, feature_names)
    else:
        model, encoders, feature_names = train_pipeline()
        demo(model, encoders, feature_names)


