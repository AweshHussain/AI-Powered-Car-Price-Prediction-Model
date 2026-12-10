# 🚗 AI Car Price Prediction

A production-ready, AI-powered web application that predicts the **market price of a used car** using a Random Forest Regression model trained on real-world data.

---

## 📁 Project Structure

```
project/
│
├── app.py                  ← Flask backend (routes, preprocessing, prediction)
├── requirements.txt        ← Python dependencies
├── car_price_model.pkl     ← Trained Random Forest model
├── feature_names.pkl       ← Ordered feature names from training
│
├── templates/
│     └── index.html        ← Main HTML interface (served by Flask)
│
├── static/
│     ├── css/
│     │     └── style.css   ← Premium dark-theme stylesheet
│     │
│     ├── js/
│     │     └── script.js   ← Frontend logic (fetch, animations, UI state)
│     │
│     └── images/           ← Static image assets (if any)
│
└── README.md               ← This file
```

---

## ⚙️ Installation

### 1 — Prerequisites

- Python **3.8+**
- `pip` package manager

### 2 — Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Application

```bash
python app.py
```

Then open your browser and visit:

```
http://127.0.0.1:5000
```

---

## 🔌 API Reference

### `GET /`
Returns the main web interface (`templates/index.html`).

### `POST /predict`

Accepts a JSON body and returns a predicted price.

**Request body:**
```json
{
  "brand":        "Maruti",
  "model":        "Swift",
  "year":         2019,
  "km_driven":    45000,
  "fuel":         "Petrol",
  "seller_type":  "Dealer",
  "transmission": "Manual",
  "owner":        "First",
  "mileage":      18.5,
  "engine":       1197,
  "max_power":    82,
  "seats":        5
}
```

**Success response:**
```json
{
  "success": true,
  "predicted_price": 620000
}
```

**Error response:**
```json
{
  "success": false,
  "error": "Missing or empty required fields: mileage"
}
```

---

## 🧠 How the Prediction Works

1. The user fills in the form on the web UI.
2. JavaScript sends the data as JSON to `POST /predict`.
3. Flask validates every field server-side.
4. The input is converted to a `pandas` DataFrame.
5. `pd.get_dummies()` is applied — **mirroring the training notebook exactly**.
6. Missing columns (those present in training but absent in the new sample) are filled with `0`.
7. Columns are reordered to match `feature_names.pkl`.
8. The `RandomForestRegressor` loaded from `car_price_model.pkl` predicts the price.
9. The result is returned as JSON and displayed in the UI.

---

## 🛠️ Technology Stack

| Layer      | Technology                          |
|------------|-------------------------------------|
| Frontend   | HTML5, CSS3, Vanilla JavaScript     |
| Backend    | Python 3, Flask, Flask-CORS         |
| ML Model   | scikit-learn RandomForestRegressor  |
| Data       | pandas, numpy                       |
| Serialise  | joblib                              |

---

## 📝 Notes

- The `car_price_model.pkl` and `feature_names.pkl` files must be in the **root of the project** (same directory as `app.py`).
- `debug=False` in production. Set `debug=True` in `app.py` for local development to enable auto-reload.
- The model was trained without columns like `Color`, `Location`, `Max Torque`, and `Drivetrain`. Those missing columns are automatically zero-filled during inference.

---

© 2026 AI Car Price Predictor
