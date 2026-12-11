# Dr. Potato - AI-Powered Potato Leaf Disease Detection

A B.Tech AI & ML minor project built with Python, Flask, TensorFlow/Keras, HTML, CSS, and Vanilla JavaScript.

## Model Details
- **Architecture:** EfficientNetB0 (transfer learning)
- **Input:** 224x224 RGB, float32, pixel range 0-255 (built-in EfficientNetB0 preprocessing; no `/255` scaling)
- **Classes (exact order):**
  1. Early Blight
  2. Late Blight
  3. Healthy
- **Validation Accuracy:** 98.84%
- **Training Accuracy:** 99.36%
- *Note: Validation and training accuracy are not independent test accuracy figures.*

## Before Running
1. Copy your existing `potato_model.keras` into `dr_potato/models/`
2. Copy your existing reaction GIFs into `dr_potato/money_reaction/` (do not rename or modify them)

## Windows Setup & Run (PowerShell)
```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```
Open `http://127.0.0.1:5050` in your browser.
