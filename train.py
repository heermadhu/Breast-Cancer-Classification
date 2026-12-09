
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    make_scorer
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Class labels:
# 0 = Malignant
# 1 = Benign

# --------------------------------------------------
# TASK 1: LOAD AND EXPLORE DATA
# --------------------------------------------------

def load_data():
    dataset = load_breast_cancer()

    X = pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )

    y = pd.Series(
        dataset.target,
        name="target"
    )

    return X, y, dataset


def explore_data(X, y):
    print("\n========== FIRST 10 ROWS ==========")
    print(X.head(10))

    print("\n========== DATA DIMENSIONS ==========")
    print("Features:", X.shape)
    print("Target:", y.shape)

    print("\n========== SUMMARY STATISTICS ==========")
    print(X.describe().T)

    print("\n========== TARGET LABELS ==========")
    print(y.value_counts().sort_index())

    print("\nClass names:")
    print("0 = Malignant")
    print("1 = Benign")

    print("\n========== MISSING VALUES ==========")
    print(X.isnull().sum())

    print("\nTotal missing values:", X.isnull().sum().sum())

    print("\n========== DUPLICATES ==========")
    duplicates = X.duplicated().sum()
    print("Duplicate feature rows:", duplicates)

    # Remove duplicates consistently from X and y.
    # This preserves the corresponding target labels.
    if duplicates > 0:
        keep = ~X.duplicated()
        X = X.loc[keep].reset_index(drop=True)
        y = y.loc[keep].reset_index(drop=True)
        print("Duplicate rows removed:", duplicates)
    else:
        print("No duplicates found. No rows removed.")

    # Class distribution plot
    plt.figure(figsize=(7, 5))

    counts = y.value_counts().sort_index()

    plt.bar(
        ["Malignant (0)", "Benign (1)"],
        counts.values
    )

    plt.title("Breast Cancer Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of Samples")
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "class_distribution.png")
    )
    plt.close()

    # Correlation heatmap
    correlation = X.corr()

    plt.figure(figsize=(14, 12))

    plt.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(label="Correlation")

    plt.xticks(
        range(len(X.columns)),
        X.columns,
        rotation=90,
        fontsize=7
    )

    plt.yticks(
        range(len(X.columns)),
        X.columns,
        fontsize=7
    )

    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
    )
    plt.close()

    return X, y


# --------------------------------------------------
# TASK 2: TRAIN-TEST SPLIT
# --------------------------------------------------

def split_data(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\n========== TRAIN TEST SPLIT ==========")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# TASK 3: MODEL DEVELOPMENT
# --------------------------------------------------

def build_models():
    models = {
        "Dummy Baseline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", DummyClassifier(
                strategy="most_frequent"
            ))
        ]),

        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=5000,
                random_state=RANDOM_STATE
            ))
        ]),

        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=300,
                random_state=RANDOM_STATE,
                class_weight="balanced",
                n_jobs=-1
            ))
        ])
    }

    return models


def run_cross_validation(models, X_train, y_train):
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Recall for malignant cases, where malignant = label 0
    malignant_recall = make_scorer(
        recall_score,
        pos_label=0,
        zero_division=0
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall_benign": "recall",
        "f1": "f1",
        "malignant_recall": malignant_recall
    }

    results = {}

    print("\n========== 5-FOLD CROSS VALIDATION ==========")

    for name, model in models.items():
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        results[name] = {
            metric: float(np.mean(scores[f"test_{metric}"]))
            for metric in scoring
        }

        print(f"\nModel: {name}")

        for metric, value in results[name].items():
            print(f"{metric}: {value:.4f}")

    # Select the model using malignant recall first.
    # F1 is used as the secondary selection criterion.
    # Test data is not used to select the model.
    eligible_models = [
        name for name in results
        if name != "Dummy Baseline"
    ]

    best_model_name = max(
        eligible_models,
        key=lambda name: (
            results[name]["malignant_recall"],
            results[name]["f1"]
        )
    )

    print("\nSelected model:", best_model_name)
    print("Selection priority: malignant recall, then F1")

    return results, best_model_name


# --------------------------------------------------
# TASK 4: FINAL TEST EVALUATION
# --------------------------------------------------

def evaluate_model(model, model_name, X_test, y_test):
    print("\n========== FINAL TEST EVALUATION ==========")

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    malignant_recall = recall_score(
        y_test,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    malignant_false_negatives = int(cm[0, 1])

    metrics = {
        "selected_model": model_name,
        "accuracy": float(accuracy),
        "precision_benign": float(precision),
        "recall_benign": float(recall),
        "f1_benign": float(f1),
        "malignant_recall": float(malignant_recall),
        "malignant_predicted_benign": malignant_false_negatives
    }

    print(json.dumps(metrics, indent=4))

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Malignant", "Benign"],
            zero_division=0
        )
    )

    print("\n========== CONFUSION MATRIX ==========")
    print("Rows = Actual | Columns = Predicted")
    print("Order: Malignant (0), Benign (1)")
    print(cm)

    print(
        "\nMalignant recall:",
        f"{malignant_recall:.4f}"
    )

    print(
        "Malignant cases predicted benign:",
        malignant_false_negatives
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Malignant", "Benign"]
    )

    disp.plot(cmap="Blues")

    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    )
    plt.close()

    return metrics


# --------------------------------------------------
# INFORMATIVE FEATURES
# --------------------------------------------------

def show_informative_features(model, X_train):
    classifier = model.named_steps["classifier"]

    if hasattr(classifier, "feature_importances_"):
        importance = classifier.feature_importances_

    elif hasattr(classifier, "coef_"):
        importance = np.abs(classifier.coef_[0])

    else:
        print("Feature importance is not available.")
        return

    feature_importance = pd.Series(
        importance,
        index=X_train.columns
    ).sort_values(ascending=False)

    print("\n========== TOP 5 INFORMATIVE FEATURES ==========")
    print(feature_importance.head(5))

    feature_importance.to_csv(
        os.path.join(OUTPUT_DIR, "feature_importance.csv")
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    X, y, dataset = load_data()

    X, y = explore_data(X, y)

    X_train, X_test, y_train, y_test = split_data(X, y)

    models = build_models()

    cv_results, best_model_name = run_cross_validation(
        models,
        X_train,
        y_train
    )

    # Fit selected pipeline using training data only.
    final_model = models[best_model_name]

    final_model.fit(X_train, y_train)

    metrics = evaluate_model(
        final_model,
        best_model_name,
        X_test,
        y_test
    )

    show_informative_features(
        final_model,
        X_train
    )

    # Save complete pipeline, including preprocessing.
    joblib.dump(
        final_model,
        os.path.join(OUTPUT_DIR, "model.joblib")
    )

    with open(
        os.path.join(OUTPUT_DIR, "cv_results.json"),
        "w"
    ) as f:
        json.dump(cv_results, f, indent=4)

    with open(
        os.path.join(OUTPUT_DIR, "test_metrics.json"),
        "w"
    ) as f:
        json.dump(metrics, f, indent=4)

    print("\nModel saved successfully.")
    print("Location: outputs/model.joblib")

    print("\nAll outputs generated successfully.")


if __name__ == "__main__":
    main()
