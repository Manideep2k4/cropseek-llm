"""
core/disease_detector.py  — FIXED VERSION
==========================================
Fixes from audit:
  [FIX #2] Corrected DISEASE_CLASSES ordering to match PlantVillage dataset exactly
           - Class 24: Soybean___Septoria_brown_spot → Soybean___healthy (WRONG in original)
           - Classes 35/36: Tomato mosaic / TYLCV were swapped (WRONG in original)
  [FIX #4] Changed Resize from (224,224) to (256,256) to match training notebook
  [FIX B]  Severity logic now has 3 levels: high / moderate / low
"""

import os
import io
import base64
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import torchvision.models as models


# ─────────────────────────────────────────────────────────────────────────────
# [FIX #2] Correct PlantVillage class ordering
# Source: Official PlantVillage / vipoooool/new-plant-diseases-dataset on Kaggle
# The model.pth was trained with this exact ordering — any deviation = wrong labels
# ─────────────────────────────────────────────────────────────────────────────
DISEASE_CLASSES = {
    0:  "Apple___Apple_scab",
    1:  "Apple___Black_rot",
    2:  "Apple___Cedar_apple_rust",
    3:  "Apple___healthy",
    4:  "Blueberry___healthy",
    5:  "Cherry_(including_sour)___Powdery_mildew",
    6:  "Cherry_(including_sour)___healthy",
    7:  "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    8:  "Corn_(maize)___Common_rust_",
    9:  "Corn_(maize)___Northern_Leaf_Blight",
    10: "Corn_(maize)___healthy",
    11: "Grape___Black_rot",
    12: "Grape___Esca_(Black_Measles)",
    13: "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    14: "Grape___healthy",
    15: "Orange___Haunglongbing_(Citrus_greening)",
    16: "Peach___Bacterial_spot",
    17: "Peach___healthy",
    18: "Pepper,_bell___Bacterial_spot",
    19: "Pepper,_bell___healthy",
    20: "Potato___Early_blight",
    21: "Potato___Late_blight",
    22: "Potato___healthy",
    23: "Raspberry___healthy",
    24: "Soybean___healthy",                          # [FIX #2] Was "Soybean___Septoria_brown_spot" — WRONG
    25: "Squash___Powdery_mildew",
    26: "Strawberry___Leaf_scorch",
    27: "Strawberry___healthy",
    28: "Tomato___Bacterial_spot",
    29: "Tomato___Early_blight",
    30: "Tomato___Late_blight",
    31: "Tomato___Leaf_Mold",
    32: "Tomato___Septoria_leaf_spot",
    33: "Tomato___Spider_mites Two-spotted_spider_mite",
    34: "Tomato___Target_Spot",
    35: "Tomato___Tomato_Yellow_Leaf_Curl_Virus",     # [FIX #2] Was "Tomato_mosaic_virus" — swapped
    36: "Tomato___Tomato_mosaic_virus",               # [FIX #2] Was "TYLCV" — swapped
    37: "Tomato___healthy",
}


class DiseaseDetector:

    BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pth")

    def __init__(self, model_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model_path = model_path or self.MODEL_PATH

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ Disease model not found at {model_path}")

        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(DISEASE_CLASSES))
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

        # [FIX #4] Training notebook used 256x256 — must match here
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),      # was (224, 224) — WRONG
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225],
            ),
        ])

    # ── Public APIs ───────────────────────────────────────────────────────────

    def predict_from_image_path(self, image_path: str) -> dict:
        try:
            img = Image.open(image_path).convert("RGB")
            return self._predict(img)
        except Exception as e:
            return {
                "type": "disease_detection",
                "success": False,
                "error": f"Failed to open image: {str(e)}"
            }

    def predict_from_base64(self, base64_str: str) -> dict:
        try:
            img_data = base64.b64decode(base64_str)
            img = Image.open(io.BytesIO(img_data)).convert("RGB")
            return self._predict(img)
        except Exception as e:
            return {
                "type": "disease_detection",
                "success": False,
                "error": f"Invalid image data: {str(e)}"
            }

    # ── Core Prediction ───────────────────────────────────────────────────────

    def _predict(self, img: Image.Image) -> dict:
        try:
            img_tensor = self.transform(img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                outputs = self.model(img_tensor)
                probs   = torch.nn.functional.softmax(outputs, dim=1)
                top3    = torch.topk(probs, k=3, dim=1)

            top3_indices = top3.indices[0].tolist()
            top3_probs   = top3.values[0].tolist()

            best_idx       = top3_indices[0]
            best_conf      = top3_probs[0]
            disease_name   = DISEASE_CLASSES.get(best_idx, "Unknown")
            crop_name      = disease_name.split("___")[0]

            # [FIX B] Severity with 3 levels
            if best_conf >= 0.85:
                severity = "high"
            elif best_conf >= 0.55:
                severity = "moderate"
            else:
                severity = "low"

            # Top-3 alternatives
            alternatives = [
                {
                    "class":      DISEASE_CLASSES.get(top3_indices[i], "Unknown"),
                    "confidence": round(top3_probs[i], 4),
                }
                for i in range(len(top3_indices))
            ]

            return {
                "type": "disease_detection",
                "success": True,
                "primary_disease": disease_name,
                "crop": crop_name,
                "confidence": round(best_conf, 4),
                "is_healthy": "healthy" in disease_name.lower(),
                "severity": severity,
                "diagnosis_explanation": (
                    f"The model detected {disease_name} "
                    f"with {round(best_conf * 100, 2)}% confidence."
                ),
                "top_3": alternatives,
                "treatment_recommendations": self._get_recommendations(disease_name),
            }

        except Exception as e:
            return {
                "type":    "disease_detection",
                "success": False,
                "error":   str(e),
            }

    # ── Treatment Recommendations ─────────────────────────────────────────────

    def _get_recommendations(self, disease_name: str) -> list:
        dk = disease_name.lower()

        RECS = {
            "tomato___early_blight": [
                "Remove and destroy infected leaves immediately",
                "Apply mancozeb or chlorothalonil fungicide",
                "Improve field air circulation by wider spacing",
                "Avoid overhead irrigation — use drip irrigation",
            ],
            "tomato___late_blight": [
                "Apply metalaxyl or cymoxanil immediately",
                "Remove and burn all infected plant material",
                "Avoid overhead watering; water early morning",
                "Use resistant varieties in next season",
            ],
            "tomato___leaf_mold": [
                "Reduce humidity by improving ventilation",
                "Apply copper-based fungicide",
                "Remove affected leaves and destroy them",
            ],
            "tomato___septoria_leaf_spot": [
                "Apply chlorothalonil or mancozeb",
                "Practice crop rotation (avoid tomato for 2 seasons)",
                "Remove lower infected leaves promptly",
            ],
            "tomato___bacterial_spot": [
                "Apply copper hydroxide spray",
                "Avoid working in wet fields to prevent spread",
                "Use certified disease-free seeds",
            ],
            "potato___early_blight": [
                "Apply mancozeb or azoxystrobin fungicide",
                "Practice 3-year crop rotation",
                "Use certified disease-free seed potatoes",
            ],
            "potato___late_blight": [
                "Apply metalaxyl + mancozeb immediately",
                "Destroy infected plant material (do not compost)",
                "Ensure proper potato storage conditions",
                "Use resistant varieties next season",
            ],
            "apple___apple_scab": [
                "Apply myclobutanil or captan before bud break",
                "Rake and destroy fallen leaves",
                "Prune for better air circulation",
            ],
            "corn_(maize)___common_rust_": [
                "Apply azoxystrobin or propiconazole fungicide",
                "Plant resistant hybrid varieties",
                "Early planting to avoid peak infection period",
            ],
            "grape___black_rot": [
                "Apply mancozeb during early shoot growth",
                "Remove and destroy all mummified fruit",
                "Prune to improve air circulation",
            ],
        }

        for key, recs in RECS.items():
            if key in dk:
                return recs

        if "healthy" in dk:
            return [
                "Plant looks healthy! Continue regular monitoring.",
                "Maintain good field hygiene and balanced fertilization.",
            ]

        return [
            "Consult your local agricultural extension officer",
            "Apply appropriate broad-spectrum fungicide/pesticide",
            "Maintain field hygiene and practice crop rotation",
            "Remove and destroy infected plant material",
        ]


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python disease_detector.py <image_path>")
        sys.exit(1)

    detector = DiseaseDetector()
    result   = detector.predict_from_image_path(sys.argv[1])
    import json
    print(json.dumps(result, indent=2))