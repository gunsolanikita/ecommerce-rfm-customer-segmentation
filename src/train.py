import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "Online Retail.xlsx"
)

PROCESSED_DIR = (
    BASE_DIR
    / "data"
    / "processed"
)

MODEL_DIR = (
    BASE_DIR
    / "models"
)


# Create folders if they do not exist
PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# PERSONA MAPPING
# ============================================================

PERSONA_MAP = {
    0: "Champions",
    1: "Inactive / Lost",
    2: "New / Promising",
    3: "Regular Customers"
}


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLoading dataset...")

    df = pd.read_excel(
        RAW_DATA_PATH
    )

    print(
        f"Original dataset shape: {df.shape}"
    )

    return df


# ============================================================
# DATA CLEANING
# ============================================================

def clean_data(df):

    print("\nCleaning dataset...")

    df = df.copy()

    # Remove transactions without CustomerID
    df = df.dropna(
        subset=["CustomerID"]
    )

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Convert invoice number to string
    df["InvoiceNo"] = (
        df["InvoiceNo"]
        .astype(str)
    )

    # Remove cancelled transactions
    df = df[
        ~df["InvoiceNo"]
        .str.startswith("C")
    ]

    # Keep positive quantities
    df = df[
        df["Quantity"] > 0
    ]

    # Keep positive prices
    df = df[
        df["UnitPrice"] > 0
    ]

    # Convert date
    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"]
    )

    # Convert CustomerID
    df["CustomerID"] = (
        df["CustomerID"]
        .astype(int)
    )

    # Create transaction value
    df["TotalPrice"] = (
        df["Quantity"]
        * df["UnitPrice"]
    )

    print(
        f"Clean dataset shape: {df.shape}"
    )

    return df


# ============================================================
# CREATE RFM DATASET
# ============================================================

def create_rfm(df):

    print("\nCreating RFM features...")

    # Use one day after final transaction
    analysis_date = (
        df["InvoiceDate"].max()
        + pd.Timedelta(days=1)
    )

    # --------------------------------------------------------
    # RECENCY
    # --------------------------------------------------------

    recency = (
        df.groupby("CustomerID")[
            "InvoiceDate"
        ]
        .max()
        .reset_index()
    )

    recency["Recency"] = (
        analysis_date
        - recency["InvoiceDate"]
    ).dt.days

    recency = recency[
        [
            "CustomerID",
            "Recency"
        ]
    ]

    # --------------------------------------------------------
    # FREQUENCY
    # --------------------------------------------------------

    frequency = (
        df.groupby("CustomerID")[
            "InvoiceNo"
        ]
        .nunique()
        .reset_index()
    )

    frequency.columns = [
        "CustomerID",
        "Frequency"
    ]

    # --------------------------------------------------------
    # MONETARY
    # --------------------------------------------------------

    monetary = (
        df.groupby("CustomerID")[
            "TotalPrice"
        ]
        .sum()
        .reset_index()
    )

    monetary.columns = [
        "CustomerID",
        "Monetary"
    ]

    # --------------------------------------------------------
    # MERGE RFM
    # --------------------------------------------------------

    rfm = (
        recency
        .merge(
            frequency,
            on="CustomerID"
        )
        .merge(
            monetary,
            on="CustomerID"
        )
    )

    print(
        f"RFM dataset shape: {rfm.shape}"
    )

    return rfm


# ============================================================
# PREPROCESS RFM
# ============================================================

def preprocess_rfm(rfm):

    print(
        "\nApplying log transformation "
        "and feature scaling..."
    )

    features = rfm[
        [
            "Recency",
            "Frequency",
            "Monetary"
        ]
    ].copy()

    # Log transformation
    transformed = np.log1p(
        features
    )

    # Standardization
    scaler = StandardScaler()

    scaled = scaler.fit_transform(
        transformed
    )

    scaled_df = pd.DataFrame(
        scaled,
        columns=[
            "Recency",
            "Frequency",
            "Monetary"
        ],
        index=rfm.index
    )

    return scaled_df, scaler


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_clusters(
    scaled_df,
    min_k=2,
    max_k=10
):

    print(
        "\nEvaluating cluster counts..."
    )

    results = []

    for k in range(
        min_k,
        max_k + 1
    ):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(
            scaled_df
        )

        inertia = model.inertia_

        silhouette = silhouette_score(
            scaled_df,
            labels
        )

        results.append(
            {
                "K": k,
                "Inertia": inertia,
                "SilhouetteScore":
                    silhouette
            }
        )

        print(
            f"K={k} | "
            f"Inertia={inertia:.2f} | "
            f"Silhouette={silhouette:.4f}"
        )

    return pd.DataFrame(
        results
    )


# ============================================================
# TRAIN FINAL MODEL
# ============================================================

def train_model(
    scaled_df,
    final_k=4
):

    print(
        f"\nTraining final K-Means "
        f"model with K={final_k}..."
    )

    model = KMeans(
        n_clusters=final_k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(
        scaled_df
    )

    return model, labels


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    clean_df,
    rfm,
    evaluation_df,
    scaler,
    model
):

    print("\nSaving project outputs...")

    # Clean transaction data
    clean_df.to_csv(
        PROCESSED_DIR
        / "cleaned_retail_data.csv",
        index=False
    )

    # RFM data
    rfm[
        [
            "CustomerID",
            "Recency",
            "Frequency",
            "Monetary"
        ]
    ].to_csv(
        PROCESSED_DIR
        / "rfm_customer_data.csv",
        index=False
    )

    # Segmented customers
    rfm.to_csv(
        PROCESSED_DIR
        / "customer_segments.csv",
        index=False
    )

    # Model evaluation
    evaluation_df.to_csv(
        PROCESSED_DIR
        / "model_evaluation.csv",
        index=False
    )

    # Save scaler
    joblib.dump(
        scaler,
        MODEL_DIR
        / "scaler.pkl"
    )

    # Save model
    joblib.dump(
        model,
        MODEL_DIR
        / "kmeans_model.pkl"
    )

    print(
        "All files saved successfully."
    )


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def main():

    print(
        "=" * 60
    )

    print(
        "E-COMMERCE RFM CUSTOMER "
        "SEGMENTATION TRAINING"
    )

    print(
        "=" * 60
    )

    # 1. Load
    df = load_data()

    # 2. Clean
    clean_df = clean_data(
        df
    )

    # 3. RFM
    rfm = create_rfm(
        clean_df
    )

    # 4. Preprocess
    scaled_df, scaler = (
        preprocess_rfm(
            rfm
        )
    )

    # 5. Evaluate different K values
    evaluation_df = (
        evaluate_clusters(
            scaled_df
        )
    )

    # 6. Train final model
    model, labels = (
        train_model(
            scaled_df,
            final_k=4
        )
    )

    # 7. Attach cluster labels
    rfm["Cluster"] = labels

    # 8. Attach personas
    rfm["Persona"] = (
        rfm["Cluster"]
        .map(PERSONA_MAP)
    )

    # 9. Save everything
    save_results(
        clean_df,
        rfm,
        evaluation_df,
        scaler,
        model
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print(
        "\nFinal Cluster Summary:"
    )

    summary = (
        rfm.groupby(
            [
                "Cluster",
                "Persona"
            ]
        )
        .agg(
            Customers=(
                "CustomerID",
                "count"
            ),
            Avg_Recency=(
                "Recency",
                "mean"
            ),
            Avg_Frequency=(
                "Frequency",
                "mean"
            ),
            Avg_Monetary=(
                "Monetary",
                "mean"
            )
        )
        .round(2)
    )

    print(summary)

    print(
        "\nTraining completed successfully!"
    )

    print(
        "=" * 60
    )


# ============================================================
# RUN SCRIPT
# ============================================================

if __name__ == "__main__":
    main()