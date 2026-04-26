"""
scripts/train_models.py
Train all ML models before API startup.
"""

import os
import sys
import time
import logging
from pathlib import Path

# Project root
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

# Paths
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
)

logger = logging.getLogger("trainer")


# ─────────────────────────────────────────────
# Train crop model
# ─────────────────────────────────────────────

def train_crop(
    csv_path: Path = DATA_DIR / "Crop_recommendation.csv",
    ext_csv_path: Path = DATA_DIR / "synthetic_102_crop_dataset.csv",
):
    logger.info("─" * 50)
    logger.info("Training Crop Recommendation Model")
    logger.info("─" * 50)

    if not csv_path.exists():
        logger.error(
            f"Dataset not found: {csv_path}"
        )
        return False

    from core.Crop_recommender import CropRecommender

    t0 = time.time()

    rec = CropRecommender()

    rec.fit(
        csv_path=str(csv_path),
        save_path=str(
            MODEL_DIR / "crop_model.pkl"
        ),
    )

    # Train extended fallback model
    if ext_csv_path.exists():
        rec.fit_extended(
            str(ext_csv_path)
        )
        logger.info(
            "✅ Extended crop model trained"
        )

    metrics = rec.evaluate(
        str(csv_path)
    )

    elapsed = time.time() - t0

    logger.info(
        f"✅ Crop model saved → "
        f"{MODEL_DIR / 'crop_model.pkl'}"
    )

    logger.info(
        f"   Top-1 Accuracy : "
        f"{metrics['top1_accuracy']:.4f}"
    )

    logger.info(
        f"   Top-3 Accuracy : "
        f"{metrics['top3_accuracy']:.4f}"
    )

    logger.info(
        f"   Macro F1       : "
        f"{metrics['macro_f1']:.4f}"
    )

    logger.info(
        f"   Uncertain rate : "
        f"{metrics['uncertain_prediction_rate']:.2%}"
    )

    logger.info(
        f"   Training time  : "
        f"{elapsed:.1f}s"
    )

    return True


# ─────────────────────────────────────────────
# Train fertilizer model
# ─────────────────────────────────────────────

def train_fertilizer(
    csv_path: Path = DATA_DIR / "Fertilizer Prediction.csv"
):
    logger.info("─" * 50)
    logger.info("Training Fertilizer Recommendation Model")
    logger.info("─" * 50)

    if not csv_path.exists():
        logger.error(
            f"Dataset not found: {csv_path}"
        )
        return False

    from core.fertilizer_rec import (
        load_data,
        clean_data,
        split_data,
        Encoders,
        train_best_model,
        evaluate,
        save_model,
    )

    t0 = time.time()

    df = load_data(
        str(csv_path)
    )

    df = clean_data(df)

    encoders = Encoders()

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        feature_names,
    ) = split_data(
        df,
        encoders
    )

    n_classes = len(
        encoders.fert.classes_
    )

    model, model_name = train_best_model(
        X_train,
        y_train,
        X_val,
        y_val,
        n_classes
    )

    metrics = evaluate(
        model,
        X_test,
        y_test,
        encoders
    )

    save_model(
        model,
        encoders,
        feature_names
    )

    elapsed = time.time() - t0

    logger.info(
        f"✅ Fertilizer model saved → "
        f"{MODEL_DIR / 'fertilizer_model.pkl'}"
    )

    logger.info(
        f"   Model Used     : "
        f"{model_name}"
    )

    logger.info(
        f"   Test Accuracy  : "
        f"{metrics.get('accuracy', 'N/A')}"
    )

    logger.info(
        f"   Training time  : "
        f"{elapsed:.1f}s"
    )

    return True


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":

    logger.info("=" * 50)
    logger.info(
        "Agriculture AI — Model Training Pipeline"
    )
    logger.info("=" * 50)

    results = {}

    results["crop"] = train_crop()

    try:
        results["fertilizer"] = (
            train_fertilizer()
        )

    except Exception as e:
        logger.error(
            f"Fertilizer training failed: {e}"
        )

        results["fertilizer"] = False

    logger.info("=" * 50)
    logger.info("Training Summary")
    logger.info("=" * 50)

    for name, ok in results.items():

        status = (
            "✅ SUCCESS"
            if ok
            else "❌ FAILED"
        )

        logger.info(
            f"{name:15s} → {status}"
        )

    logger.info("")
    logger.info(
        "Disease model must exist at:"
    )

    logger.info(
        f"{MODEL_DIR / 'model.pth'}"
    )

    logger.info("=" * 50)

    if all(results.values()):
        logger.info(
            "All models trained. "
            "Run: python main.py"
        )

    else:
        logger.warning(
            "Some models failed."
        )