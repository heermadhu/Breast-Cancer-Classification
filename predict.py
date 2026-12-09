
import argparse
import joblib
import numpy as np
import os
import sys

MODEL_PATH = os.path.join("outputs", "model.joblib")
EXPECTED_FEATURES = 30

CLASS_NAMES = {
    0: "Malignant",
    1: "Benign"
}


def predict(features):
    if len(features) != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected exactly {EXPECTED_FEATURES} features, "
            f"but received {len(features)}."
        )

    try:
        features = np.array(
            [float(value) for value in features],
            dtype=float
        )
    except (TypeError, ValueError):
        raise ValueError("All features must be numeric.")

    if np.isnan(features).any():
        raise ValueError("Missing values are not allowed.")

    if np.isinf(features).any():
        raise ValueError("Infinite values are not allowed.")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Model not found. Run python train.py first."
        )

    model = joblib.load(MODEL_PATH)

    features = features.reshape(1, -1)

    prediction = int(model.predict(features)[0])

    probabilities = model.predict_proba(features)[0]

    result = {
        "predicted_class": prediction,
        "prediction": CLASS_NAMES[prediction],
        "probabilities": {
            "malignant": float(probabilities[0]),
            "benign": float(probabilities[1])
        }
    }

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Breast Cancer Classification Prediction"
    )

    parser.add_argument(
        "features",
        nargs="+",
        help="Exactly 30 numerical feature values in dataset order"
    )

    args = parser.parse_args()

    try:
        result = predict(args.features)

        print("\n========== PREDICTION RESULT ==========")

        print("Class:", result["predicted_class"])
        print("Prediction:", result["prediction"])

        print("\nProbabilities:")

        print(
            "Malignant:",
            f'{result["probabilities"]["malignant"]:.4f}'
        )

        print(
            "Benign:",
            f'{result["probabilities"]["benign"]:.4f}'
        )

        print("\nNote: Educational model only, not a clinical diagnosis.")

    except Exception as e:
        print("Error:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
