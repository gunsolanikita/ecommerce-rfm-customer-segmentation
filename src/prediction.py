import numpy as np
import pandas as pd
import joblib
from pathlib import Path


# Get main project directory
BASE_DIR = Path(__file__).resolve().parent.parent


# Model paths
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
MODEL_PATH = BASE_DIR / "models" / "kmeans_model.pkl"


# Load trained scaler and K-Means model
scaler = joblib.load(SCALER_PATH)
kmeans = joblib.load(MODEL_PATH)


# Cluster → Persona mapping
PERSONA_MAP = {
    0: "Champions",
    1: "Inactive / Lost",
    2: "New / Promising",
    3: "Regular Customers"
}


def predict_customer_segment(recency, frequency, monetary):

    # Validate input
    if recency < 0:
        raise ValueError("Recency cannot be negative.")

    if frequency <= 0:
        raise ValueError("Frequency must be greater than 0.")

    if monetary < 0:
        raise ValueError("Monetary value cannot be negative.")

    # Create customer RFM record
    customer = pd.DataFrame(
        [[recency, frequency, monetary]],
        columns=[
            "Recency",
            "Frequency",
            "Monetary"
        ]
    )

    # Same log transformation used during training
    customer_log = np.log1p(customer)

    # Same scaler used during training
    customer_scaled = scaler.transform(customer_log)

    # Predict cluster
    cluster = int(
        kmeans.predict(customer_scaled)[0]
    )

    # Convert cluster into persona
    persona = PERSONA_MAP.get(
        cluster,
        "Unknown"
    )

    return cluster, persona