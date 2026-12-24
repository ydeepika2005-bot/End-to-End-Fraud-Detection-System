# End-to-End Fraud Detection System

**Live Demo:** [https://end-to-end-fraud-detection-system-yfsdaax4fhkkidgdkxdappf.streamlit.app/](https://end-to-end-fraud-detection-system-yfsdaax4fhkkidgdkxdappf.streamlit.app/)

A machine learning-based financial transaction fraud detection application built with Python, Scikit-learn, Random Forest, optional XGBoost/LightGBM, Joblib, Streamlit, and Plotly.

## Features
- **Complete ML Pipeline:** Data loading, inspection, duplicate removal, missing value handling, stratified train-test split, and leak-free `Pipeline` preprocessing.
- **Imbalance Handling:** Uses `class_weight="balanced"` (Random Forest / LightGBM) and `scale_pos_weight` (XGBoost).
- **Model Evaluation:** Computes real Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix on the test set.
- **Interactive Dashboard:** Pastel beige and blush-pink Streamlit UI with high-contrast black text and interactive Plotly charts.
- **Live Prediction:** Enter transaction details to predict whether a transaction is legitimate or fraudulent along with fraud probability.

## Note on Dataset
If no dataset is present at `data/sample_transactions.csv`, `train_model.py` automatically generates a clearly labeled synthetic dataset for educational and interview demonstration purposes.

## How to Run Locally (Windows)
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
