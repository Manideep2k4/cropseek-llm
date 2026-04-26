# CropSeek LLM 🌾

## AI-Powered Agriculture Decision Support System

CropSeek LLM is an intelligent agriculture assistant designed to help farmers make data-driven decisions using **Machine Learning, Deep Learning, Large Language Models (LLMs), and Live Weather Intelligence**.

It provides end-to-end agricultural support through:

* 🌱 Crop Recommendation
* 🧪 Fertilizer Recommendation
* 🍃 Plant Disease Detection
* 🌦 Live Weather-Based Crop Planning
* 🌍 Multilingual Farmer Support
* 🤖 Conversational Agricultural Assistant

The system combines predictive analytics, image classification, weather APIs, and LLM-based reasoning to provide practical agricultural guidance in real time.

---

# Features

## 1. Crop Recommendation

Recommends the best crop based on:

* Nitrogen (N)
* Phosphorus (P)
* Potassium (K)
* Soil pH
* Temperature
* Humidity
* Rainfall
* Seasonal suitability

### Intelligence pipeline:

* Primary ML model prediction
* Uncertainty scoring
* Seasonal re-ranking
* Weather suitability scoring
* Fallback recommendation pipeline

---

## 2. Fertilizer Recommendation

Suggests optimal fertilizer based on:

* Soil nutrient levels
* Crop type
* Soil type
* Moisture
* Temperature
* Humidity

Provides:

* Top fertilizer recommendations
* Confidence score
* Rule-based nutrient correction

---

## 3. Plant Disease Detection

Uses deep learning image classification to detect plant diseases from leaf images.

Provides:

* Disease name
* Confidence score
* Severity estimation
* Treatment suggestions

Supported through image upload API.

---

## 4. Live Weather Integration

Uses OpenWeather API for:

* Real-time temperature
* Humidity
* Rainfall
* Weather condition

Enables location-based crop planning.

Example:

User gives location → weather fetched → crop recommendation generated.

---

## 5. Multilingual Support

Supports:

* English
* Hindi
* Telugu
* Tamil
* Kannada

Farmers can ask questions in their native language.

---

## 6. LLM-Powered Chat Assistant

Supports natural conversation for:

* Crop advice
* Fertilizer advice
* Disease guidance
* Weather planning

Integrated with Ollama for local inference.

Fallback system available when LLM fails.

---

# Tech Stack

## Backend

* FastAPI
* Python
* Uvicorn

## Machine Learning

* Scikit-learn
* RandomForest
* Feature engineering

## Deep Learning

* PyTorch
* CNN-based plant disease classifier

## LLM

* Ollama
* Llama 3.x

## APIs

* OpenWeather API

---

# Project Structure

```text
cropseek-llm/
├── core/
├── routes/
├── tools/
├── services/
├── llm/
├── schemas/
├── scripts/
├── utils/
├── data/
├── models/
├── notebooks/
├── main.py
├── config.py
├── requirements.txt
├── env.example
└── README.md
```

---

# Installation

## Clone repository

```bash
git clone https://github.com/Manideep2k4/cropseek-llm.git
cd cropseek-llm
```

## Create virtual environment

```bash
python -m venv .venv
```

## Activate environment

### Windows

```bash
.venv\Scripts\activate
```

### Linux/macOS

```bash
source .venv/bin/activate
```

## Install dependencies

```bash
pip install -r requirements.txt
```

---

# Environment Setup

Create `.env`

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:1b
WEATHER_API_KEY=your_api_key_here
```

---

# Model Setup

Included:

* crop_model.pkl
* fertilizer_model.pkl
* encoders.pkl
* feature_names.pkl

Not included:

* model.pth

To generate disease model:

Use notebook:

```text
notebooks/plant_disease_training.ipynb
```

Save trained file here:

```text
models/model.pth
```

---

# Running the Project

Start server:

```bash
python main.py
```

API docs:

```text
http://localhost:8000/docs
```

---

# API Endpoints

## Crop Recommendation

POST `/api/crop`

Input:

```json
{
  "N": 90,
  "P": 42,
  "K": 43,
  "temperature": 28,
  "humidity": 82,
  "ph": 6.5,
  "rainfall": 202
}
```

---

## Fertilizer Recommendation

POST `/api/fertilizer`

Input:

```json
{
  "temperature": 28,
  "humidity": 65,
  "moisture": 40,
  "nitrogen": 37,
  "phosphorous": 0,
  "potassium": 0,
  "soil_type": "Sandy",
  "crop_type": "Maize"
}
```

---

## Disease Detection

POST `/api/disease`

Upload leaf image.

Returns:

* Disease prediction
* Confidence
* Treatment recommendations

---

## Chat Assistant

POST `/api/chat`

Input:

```json
{
  "query": "My soil has N=90 P=42 K=43. What crop should I grow?"
}
```

---

# Example Use Cases

* Farmer checks best crop for current soil
* Farmer asks best fertilizer for maize
* Farmer uploads diseased leaf image
* Farmer asks in Hindi/Telugu
* Farmer asks location-based crop advice

---

# Future Improvements

* Market price prediction
* Yield prediction
* Soil health analysis
* Pest detection
* Satellite image crop monitoring
* Government scheme recommendations

---

# Performance

## Crop Model

* High-confidence ranking
* Seasonal re-ranking
* Weather-aware recommendations

## Fertilizer Model

* RandomForest optimized
* High test accuracy

## Disease Model

* Deep learning image classification
* Confidence-based prediction

---

# Author

Manideep P

GitHub: [https://github.com/Manideep2k4](https://github.com/Manideep2k4)

---

# License

This project is for educational, research, and agricultural assistance purposes.

---

⭐ If you found this useful, consider starring the repository.


gitDisease model (.pth) is not included due to file size.
Train it using the provided Colab notebook and place it in:

models/model.pth