import os
import logging

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

# ---------------------------------------------------------------------------
# App Initialisation
# ---------------------------------------------------------------------------

app = Flask(__name__, static_folder="public/static", static_url_path="/static")
CORS(app)  # Allow cross-origin requests (useful during development)

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Year used to compute Car_Age at both training time and prediction time.
# Must match the CURRENT_YEAR constant used in the training notebook.
CURRENT_YEAR = 2026

# ---------------------------------------------------------------------------
# Artifact / Data Loading  (loaded once at startup, not per-request)
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_artifacts():

    model_path       = os.path.join(BASE_DIR, "car_price_model.json")
    feature_path     = os.path.join(BASE_DIR, "feature_names.pkl")
    rare_models_path = os.path.join(BASE_DIR, "rare_models_list.pkl")
    csv_path         = os.path.join(BASE_DIR, "car_details_v4.csv")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(feature_path):
        raise FileNotFoundError(f"Feature file not found: {feature_path}")
    if not os.path.exists(rare_models_path):
        raise FileNotFoundError(
            f"Rare-models file not found: {rare_models_path} "
            "(required by the updated model to group rare Model values into 'Other')"
        )

    # NOTE: the model is loaded via XGBoost's own native save/load format
    # (car_price_model.json), NOT joblib/pickle. XGBoost's docs explicitly
    # warn that pickling a booster is fragile across platforms/environments
    # (e.g. training on Linux, deploying on Windows) — the native format is
    # the officially supported, portable way to persist a trained model.
    model = xgb.XGBRegressor()
    model.load_model(model_path)

    feature_names = joblib.load(feature_path)
    rare_models   = set(joblib.load(rare_models_path))

    dataset = None
    if os.path.exists(csv_path):
        dataset = pd.read_csv(csv_path)
        # Drop rows with missing Make/Price - not useful for comparisons
        dataset = dataset.dropna(subset=["Make", "Price", "Year"])

    logger.info("Model loaded  : %s", model_path)
    logger.info("Features loaded: %d features", len(feature_names))
    logger.info("Rare models loaded: %d models grouped into 'Other'", len(rare_models))
    logger.info("Dataset loaded: %s rows", "N/A" if dataset is None else len(dataset))
    return model, feature_names, rare_models, dataset


# Load artifacts at module level so they are available for every request
try:
    MODEL, FEATURE_NAMES, RARE_MODELS, DATASET = load_artifacts()
except Exception as exc:
    logger.critical("FATAL: Could not load model artifacts — %s", exc)
    MODEL         = None
    FEATURE_NAMES = []
    RARE_MODELS   = set()
    DATASET       = None


# ---------------------------------------------------------------------------
# Feature importance — computed once at startup, aggregated to plain-English
# categories so the frontend can show "what actually drives the price".
# ---------------------------------------------------------------------------

# Categorical bases that get one-hot encoded (pd.get_dummies uses "Base_Value").
# NOTE: "Model" was replaced with "Model_grouped" in the updated pipeline —
# rare car models (<3 occurrences in training) are bucketed into "Other"
# before one-hot encoding to avoid an overfit-prone, sparse feature matrix.
CATEGORICAL_BASES = [
    "Make", "Model_grouped", "Fuel Type", "Transmission", "Location",
    "Color", "Owner", "Seller Type", "Drivetrain",
]

# Numeric bases that pass through get_dummies unchanged.
# NOTE: "Car_Age" (= CURRENT_YEAR - Year) was added alongside "Year" in the
# updated pipeline as an extra engineered feature.
NUMERIC_BASES = [
    "Year", "Car_Age", "Kilometer", "Length", "Width", "Height",
    "Seating Capacity", "Fuel Tank Capacity",
    "Engine", "Max Power", "Max Torque",
]

# Fields the current HTML form actually collects from the user.
# Anything NOT in this set is silently zero-filled in preprocess() below —
# this list is used purely to flag that fact back to the frontend.
# "Car_Age" and "Model_grouped" are derived from "Year" and "Model", both of
# which the form collects, so they count as collected.
FORM_COLLECTED_BASES = {
    "Year", "Car_Age", "Kilometer", "Engine", "Max Power",
    "Seating Capacity", "Make", "Model_grouped", "Fuel Type",
    "Transmission", "Owner", "Seller Type",
}


def _base_category(feature_name: str) -> str:
    if feature_name in NUMERIC_BASES:
        return feature_name
    for base in CATEGORICAL_BASES:
        if feature_name.startswith(base + "_"):
            return base
    return feature_name.split("_")[0]


def compute_feature_importance():
    """Aggregate the model's per-dummy-column importances into plain
    categories, and split into 'collected' vs 'not collected' by the form.
    """
    if MODEL is None or not hasattr(MODEL, "feature_importances_"):
        return []

    agg = {}
    for name, imp in zip(FEATURE_NAMES, MODEL.feature_importances_):
        cat = _base_category(name)
        agg[cat] = agg.get(cat, 0.0) + float(imp)

    total = sum(agg.values()) or 1.0
    ranked = sorted(agg.items(), key=lambda kv: -kv[1])

    result = []
    for cat, imp in ranked:
        result.append({
            "feature": cat,
            "importance_pct": round(imp / total * 100, 2),
            "collected_by_form": cat in FORM_COLLECTED_BASES,
        })
    return result


FEATURE_IMPORTANCE = compute_feature_importance()
NOT_COLLECTED_PCT = round(
    sum(f["importance_pct"] for f in FEATURE_IMPORTANCE if not f["collected_by_form"]), 1
)


# ---------------------------------------------------------------------------
# Dropdown option data — Make / Model lists come straight from the training
# dataset, so the form can only submit values the model actually recognizes.
# ---------------------------------------------------------------------------

def compute_dropdown_options():
    if DATASET is None:
        return {"makes": [], "models_by_make": {}}

    df = DATASET.dropna(subset=["Make", "Model"])
    makes = sorted(df["Make"].unique().tolist())

    models_by_make = {}
    for make, group in df.groupby("Make"):
        models_by_make[make] = sorted(group["Model"].unique().tolist())

    return {"makes": makes, "models_by_make": models_by_make}


DROPDOWN_OPTIONS = compute_dropdown_options()

# Kilometer-driven buckets shown as a dropdown. Value sent to the model is
# the midpoint of the bucket (the model expects a single numeric Kilometer
# value, not a range).
KM_BUCKETS = [
    {"label": "0 - 10,000 km",         "value": 5000},
    {"label": "10,000 - 20,000 km",    "value": 15000},
    {"label": "20,000 - 30,000 km",    "value": 25000},
    {"label": "30,000 - 40,000 km",    "value": 35000},
    {"label": "40,000 - 50,000 km",    "value": 45000},
    {"label": "50,000 - 60,000 km",    "value": 55000},
    {"label": "60,000 - 70,000 km",    "value": 65000},
    {"label": "70,000 - 80,000 km",    "value": 75000},
    {"label": "80,000 - 90,000 km",    "value": 85000},
    {"label": "90,000 - 100,000 km",   "value": 95000},
    {"label": "100,000 - 125,000 km",  "value": 112500},
    {"label": "125,000 - 150,000 km",  "value": 137500},
    {"label": "150,000+ km",           "value": 175000},
]


# ---------------------------------------------------------------------------
# Input Validation
# ---------------------------------------------------------------------------

# Fields that the HTML form collects (must all be present in every request)
REQUIRED_FIELDS = [
    "brand", "model", "year", "km_driven",
    "fuel", "seller_type", "transmission", "owner",
    "engine", "max_power", "seats",
]

# Acceptable option sets for categorical selects
VALID_FUEL        = {"Petrol", "Diesel", "Electric", "Hybrid"}
VALID_SELLER      = {"Dealer", "Individual"}
VALID_TRANSMISSION = {"Manual", "Automatic"}
VALID_OWNER       = {"First", "Second", "Third", "Fourth & Above"}


def validate_input(data: dict) -> tuple[dict | None, str | None]:
    """Validate the raw JSON payload from the client.

    Args:
        data: The parsed JSON body from the POST request.

    Returns:
        (cleaned_dict, None)   on success
        (None, error_message)  on failure
    """
    # --- Check all required keys are present ----------------------------------
    missing = [f for f in REQUIRED_FIELDS if f not in data or str(data[f]).strip() == ""]
    if missing:
        return None, f"Missing or empty required fields: {', '.join(missing)}"

    errors = []

    # --- String fields --------------------------------------------------------
    brand = str(data["brand"]).strip()
    model = str(data["model"]).strip()
    if not brand:
        errors.append("Brand cannot be empty.")
    if not model:
        errors.append("Model cannot be empty.")

    # --- Year -----------------------------------------------------------------
    try:
        year = int(data["year"])
        if not (1990 <= year <= 2026):
            errors.append("Year must be between 1990 and 2026.")
    except (ValueError, TypeError):
        errors.append("Year must be a valid integer.")
        year = None

    # --- Kilometres driven ----------------------------------------------------
    try:
        km_driven = float(data["km_driven"])
        if km_driven < 0:
            errors.append("Kilometres driven cannot be negative.")
    except (ValueError, TypeError):
        errors.append("Kilometres driven must be a valid number.")
        km_driven = None

    # --- Categorical selects --------------------------------------------------
    fuel         = str(data["fuel"]).strip()
    seller_type  = str(data["seller_type"]).strip()
    transmission = str(data["transmission"]).strip()
    owner        = str(data["owner"]).strip()

    if fuel not in VALID_FUEL:
        errors.append(f"Invalid fuel type '{fuel}'. Must be one of: {', '.join(VALID_FUEL)}")
    if seller_type not in VALID_SELLER:
        errors.append(f"Invalid seller type '{seller_type}'. Must be one of: {', '.join(VALID_SELLER)}")
    if transmission not in VALID_TRANSMISSION:
        errors.append(f"Invalid transmission '{transmission}'. Must be one of: {', '.join(VALID_TRANSMISSION)}")
    if owner not in VALID_OWNER:
        errors.append(f"Invalid owner '{owner}'. Must be one of: {', '.join(VALID_OWNER)}")

    # --- Engine capacity ------------------------------------------------------
    try:
        engine = float(data["engine"])
        if not (600 <= engine <= 6000):
            errors.append("Engine capacity must be between 600 and 6000 cc.")
    except (ValueError, TypeError):
        errors.append("Engine capacity must be a valid number.")
        engine = None

    # --- Max power ------------------------------------------------------------
    try:
        max_power = float(data["max_power"])
        if not (30 <= max_power <= 1200):
            errors.append("Max power must be between 30 and 1200 bhp.")
    except (ValueError, TypeError):
        errors.append("Max power must be a valid number.")
        max_power = None

    # --- Seats ----------------------------------------------------------------
    try:
        seats = int(data["seats"])
        if not (2 <= seats <= 10):
            errors.append("Seats must be between 2 and 10.")
    except (ValueError, TypeError):
        errors.append("Seats must be a valid integer.")
        seats = None

    # --- Return result --------------------------------------------------------
    if errors:
        return None, " | ".join(errors)

    cleaned = {
        "brand":        brand,
        "model":        model,
        "year":         year,
        "km_driven":    km_driven,
        "fuel":         fuel,
        "seller_type":  seller_type,
        "transmission": transmission,
        "owner":        owner,
        "engine":       engine,
        "max_power":    max_power,
        "seats":        seats,
    }
    return cleaned, None


# ---------------------------------------------------------------------------
# Preprocessing  (mirrors the updated training notebook exactly)
# ---------------------------------------------------------------------------

def _sanitize_columns(columns):
    """XGBoost rejects feature names containing [ ] < characters.
    Must match the sanitization applied at training time exactly.
    """
    return [
        str(c).replace("[", "(").replace("]", ")").replace("<", "lt")
        for c in columns
    ]


def preprocess(cleaned: dict) -> pd.DataFrame:
    """Convert validated form data into a model-ready feature DataFrame.

    The updated training notebook does:
        df["Car_Age"] = CURRENT_YEAR - df["Year"]
        df["Model_grouped"] = df["Model"].where(~df["Model"].isin(rare_models), "Other")
        X = df.drop(["Price", "Model"], axis=1)
        X = pd.get_dummies(X, drop_first=True)
        X.columns = <sanitized columns>

    We must replicate those exact steps here, then:
    1. Add any columns that the training set had but this sample does not.
    2. Drop any columns this sample has that the training set did not.
    3. Reorder to match FEATURE_NAMES.

    NOTE: The training data also included Length, Width, Height, Drivetrain,
    Max Torque, Fuel Tank Capacity, Location and Color — none of which this
    form collects. Those columns are zero-filled below (step 1), which caps
    the achievable accuracy of every prediction. See FEATURE_IMPORTANCE /
    NOT_COLLECTED_PCT for how much this matters.

    Args:
        cleaned: Validated and type-coerced dictionary from validate_input().

    Returns:
        pd.DataFrame with exactly one row and columns ordered as FEATURE_NAMES.
    """
    # Group rare Model values into "Other" — same rule used at training time
    model_grouped = cleaned["model"] if cleaned["model"] not in RARE_MODELS else "Other"

    raw = {
        "Make":              cleaned["brand"],
        "Model_grouped":     model_grouped,
        "Year":              cleaned["year"],
        "Car_Age":           CURRENT_YEAR - cleaned["year"],
        "Kilometer":         cleaned["km_driven"],
        "Fuel Type":         cleaned["fuel"],
        "Transmission":      cleaned["transmission"],
        "Owner":             cleaned["owner"],
        "Seller Type":       cleaned["seller_type"],
        "Engine":            cleaned["engine"],
        "Max Power":         cleaned["max_power"],
        "Seating Capacity":  cleaned["seats"],
    }

    df_input = pd.DataFrame([raw])

    # Apply get_dummies — same call as in the training notebook
    df_dummies = pd.get_dummies(df_input)
    df_dummies.columns = _sanitize_columns(df_dummies.columns)

    # --- Align with training feature set ---
    df_dummies = df_dummies.reindex(columns=FEATURE_NAMES, fill_value=0).astype(float)

    return df_dummies


# ---------------------------------------------------------------------------
# Market comparison helpers
# ---------------------------------------------------------------------------

def _percentile_of_score(values, score: float) -> float:
    """Compute percentile rank matching scipy.stats.percentileofscore(kind='rank')."""
    arr = np.asarray(values)
    if arr.size == 0:
        return 0.0
    left = int(np.count_nonzero(arr < score))
    right = int(np.count_nonzero(arr <= score))
    plus1 = int(left < right)
    return float((left + right + plus1) * (50.0 / arr.size))


def get_market_comparison(brand: str, model_name: str, year: int, predicted_price: float) -> dict:
    """Compare a predicted price against real listings in the dataset."""
    if DATASET is None:
        return {"available": False}

    df = DATASET
    brand_mask = df["Make"].str.lower().str.strip() == brand.lower().strip()
    sub = df[brand_mask]

    used_fallback = False
    if len(sub) < 5:
        sub = df
        used_fallback = True

    brand_stats = {
        "count":  int(len(sub)),
        "avg":    round(float(sub["Price"].mean())),
        "min":    round(float(sub["Price"].min())),
        "max":    round(float(sub["Price"].max())),
        "median": round(float(sub["Price"].median())),
    }

    percentile = _percentile_of_score(sub["Price"], predicted_price)
    if percentile < 33:
        position_label = "Below market average"
    elif percentile > 67:
        position_label = "Above market average"
    else:
        position_label = "Around market average"

    # Similar real listings — same brand, closest in price to the prediction
    similar_source = df[brand_mask] if brand_mask.sum() >= 3 else df
    similar = similar_source.copy()
    similar["price_diff"] = (similar["Price"] - predicted_price).abs()
    similar = similar.sort_values("price_diff").head(5)
    similar_cars = [
        {
            "make":  row["Make"],
            "model": row["Model"],
            "year":  int(row["Year"]),
            "km":    int(row["Kilometer"]),
            "fuel":  row["Fuel Type"],
            "price": int(row["Price"]),
        }
        for _, row in similar.iterrows()
    ]

    # Price-by-year trend for the same brand (depreciation / appreciation curve)
    trend_source = df[brand_mask] if brand_mask.sum() >= 5 else df
    trend_df = (
        trend_source.groupby("Year")["Price"]
        .mean()
        .reset_index()
        .sort_values("Year")
    )
    price_by_year = [
        {"year": int(r["Year"]), "avg_price": round(float(r["Price"]))}
        for _, r in trend_df.iterrows()
    ]

    return {
        "available": True,
        "used_all_makes_fallback": used_fallback,
        "brand_stats": brand_stats,
        "percentile": round(percentile, 1),
        "position_label": position_label,
        "similar_cars": similar_cars,
        "price_by_year": price_by_year,
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    """Serve the main HTML interface."""
    return render_template("index.html")


@app.route("/options", methods=["GET"])
def options():
    """Return dropdown data sourced from the training dataset: valid Makes,
    the Models available per Make, and Kilometer-driven range buckets.
    """
    return jsonify({
        "success": True,
        "makes": DROPDOWN_OPTIONS["makes"],
        "models_by_make": DROPDOWN_OPTIONS["models_by_make"],
        "km_buckets": KM_BUCKETS,
    })


@app.route("/predict", methods=["POST"])
def predict():
    """Accept car feature JSON and return a predicted price plus market
    comparison insights.

    Expected JSON body keys:
        brand, model, year, km_driven, fuel, seller_type,
        transmission, owner, mileage, engine, max_power, seats

    Returns:
        JSON: {
            "success": true,
            "predicted_price": <int>,
            "market": {...}          # see get_market_comparison()
        }
        or {"success": false, "error": "<message>"}
    """
    if MODEL is None:
        logger.error("Prediction requested but model is not loaded.")
        return jsonify({"success": False, "error": "Model not loaded. Contact the administrator."}), 503

    if not request.is_json:
        return jsonify({"success": False, "error": "Request must be application/json."}), 400

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"success": False, "error": "Invalid or empty JSON body."}), 400

    cleaned, err = validate_input(data)
    if err:
        logger.warning("Validation failed: %s", err)
        return jsonify({"success": False, "error": err}), 422

    try:
        X = preprocess(cleaned)
    except Exception as exc:
        logger.exception("Preprocessing failed: %s", exc)
        return jsonify({"success": False, "error": f"Preprocessing error: {str(exc)}"}), 500

    try:
        # The model was trained on log1p(Price), so predictions come back in
        # log-space — they must be converted back with expm1 before use.
        pred_log = MODEL.predict(X)[0]
        price_raw = np.expm1(pred_log)
        predicted_price = int(round(float(price_raw)))
        logger.info(
            "Prediction successful — Make: %s, Model: %s, Price: %d",
            cleaned["brand"], cleaned["model"], predicted_price,
        )
    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        return jsonify({"success": False, "error": f"Prediction error: {str(exc)}"}), 500

    market = get_market_comparison(cleaned["brand"], cleaned["model"], cleaned["year"], predicted_price)

    return jsonify({
        "success": True,
        "predicted_price": predicted_price,
        "market": market,
    })


@app.route("/feature-importance", methods=["GET"])
def feature_importance():
    """Return the model's aggregated, human-readable feature importances,
    plus a flag for how much importance comes from fields this form does
    not currently collect.
    """
    if MODEL is None:
        return jsonify({"success": False, "error": "Model not loaded."}), 503

    return jsonify({
        "success": True,
        "importances": FEATURE_IMPORTANCE[:8],
        "not_collected_pct": NOT_COLLECTED_PCT,
    })


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,   # Set to True only during local development
    )
