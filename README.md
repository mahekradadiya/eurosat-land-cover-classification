# 🌍 EUROSAT Land Cover Image Classification

An end-to-end Deep Learning project that classifies satellite images into different land cover categories using **CNN** and **Transfer Learning**. The project includes data preprocessing, model training, evaluation, and deployment with **FastAPI** and **Streamlit**.

---

## 📌 Features

- Image Classification using Deep Learning
- Custom CNN
- Transfer Learning (MobileNetV2 & EfficientNetB0)
- Data Preprocessing & Augmentation
- Model Evaluation
- FastAPI Backend
- Streamlit Frontend

---

## 📂 Dataset

**EuroSAT RGB Dataset**

### Classes

- AnnualCrop
- Forest
- HerbaceousVegetation
- Highway
- Industrial
- Pasture
- PermanentCrop
- Residential
- River
- SeaLake

---

## 🛠️ Tech Stack

- Python
- TensorFlow & Keras
- NumPy & Pandas
- Matplotlib & Seaborn
- Scikit-learn
- FastAPI
- Streamlit

---

## 📁 Project Structure

```text
Land-Cover-Classification/
│
├── data/
├── models/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_model_training.ipynb
│
├── src/
├── backend/
├── frontend/
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## 🔄 Workflow

```text
Dataset
   │
   ▼
EDA
   │
   ▼
Preprocessing
   │
   ▼
Model Training
   │
   ▼
Model Evaluation
   │
   ▼
Deployment
```

---

## 🧠 Models

- Custom CNN
- MobileNetV2
- EfficientNetB0

The best-performing model is saved for deployment.

---

## 📊 Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- Classification Report
- Confusion Matrix

---

## 🚀 Run the Project

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Start FastAPI

```bash
uvicorn backend.app:app --reload
```

### Start Streamlit

```bash
streamlit run frontend/app.py
```

---

## 📌 Future Improvements

- Docker Support
- Cloud Deployment

---

## 👨‍💻 Author

**Mahek Radadiya**

GitHub: https://github.com/mahekradadiya