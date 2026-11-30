
# predict_new.py

import argparse
from pathlib import Path

import joblib
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "final_churn_model.joblib"


def main():
    parser = argparse.ArgumentParser(
        description="Predict customer churn for new customers."
    )
    parser.add_argument(
        "--input",
        default="new_customers.csv",
        help="Input CSV file containing new customers"
    )
    parser.add_argument(
        "--output",
        default="predictions.csv",
        help="Output CSV file for churn predictions"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Churn probability threshold (default: 0.5)"
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    # Load model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    # Load new customer data
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}"
        )

    new_customers = pd.read_csv(input_path)

    # Preserve customer IDs in the output, if present
    customer_ids = (
        new_customers["customerID"]
        if "customerID" in new_customers.columns
        else None
    )

    # Remove target column if accidentally included
    X_new = new_customers.drop(columns=["Churn"], errors="ignore")

    # Use the exact features expected by the trained model
    expected_features = list(model.feature_names_in_)

    missing_features = [
        col for col in expected_features
        if col not in X_new.columns
    ]

    if missing_features:
        raise ValueError(
            "Missing required features in input CSV: "
            + str(missing_features)
        )

    # Keep feature order consistent with training
    X_new = X_new[expected_features]

    # Predict churn probabilities and classes
    probabilities = model.predict_proba(X_new)[:, 1]
    predictions = (probabilities >= args.threshold).astype(int)

    # Build output
    results = pd.DataFrame({
        "Churn_Probability": probabilities,
        "Churn_Prediction": predictions,
        "Churn_Label": [
            "Yes" if pred == 1 else "No"
            for pred in predictions
        ]
    })

    if customer_ids is not None:
        results.insert(0, "customerID", customer_ids.values)

    # Save predictions
    results.to_csv(output_path, index=False)

    print("Predictions completed successfully!")
    print(f"Customers predicted: {len(results)}")
    print(f"Output saved to: {output_path.resolve()}")
    print("\nPrediction summary:")
    print(results["Churn_Label"].value_counts())


if __name__ == "__main__":
    main() 
    
    
    
    