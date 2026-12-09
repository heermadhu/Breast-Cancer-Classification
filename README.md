
# Breast Cancer Classification ML Project

## 1. Project Overview

This project implements a reproducible machine learning
solution for breast cancer classification.

The model classifies numerical breast tissue measurements
into two classes:

- 0 = Malignant
- 1 = Benign

Dataset: Wisconsin Breast Cancer Dataset

Provider: scikit-learn

This project is for educational purposes only and is not
a clinically validated diagnostic tool.

## 2. Dataset

The dataset contains:

- 569 samples
- 30 numerical features
- 2 target classes

Dataset source:

https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html

## 3. Requirements

- Python 3.10 or later
- NumPy
- Pandas
- Matplotlib
- scikit-learn
- joblib

## 4. Installation

Create and activate a virtual environment.

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Linux / macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 5. Training

Run:

```bash
python train.py
```

The training script:

1. Loads the dataset.
2. Performs exploratory data analysis.
3. Checks missing values and duplicates.
4. Creates an 80/20 stratified train-test split.
5. Performs 5-fold stratified cross-validation.
6. Compares Dummy Classifier, Logistic Regression,
   and Random Forest.
7. Selects a model using malignant recall and F1.
8. Evaluates the selected model on the test set.
9. Saves the complete model pipeline.

## 6. Generated Outputs

The outputs directory contains:

- model.joblib
- class_distribution.png
- correlation_heatmap.png
- confusion_matrix.png
- feature_importance.csv
- cv_results.json
- test_metrics.json

## 7. Prediction

The prediction script accepts exactly 30 numerical values.

Example:

```bash
python predict.py 14.0 20.0 90.0 600.0 0.1 0.2 0.3 0.1 0.2 0.1 1.0 1.0 5.0 50.0 0.01 0.02 0.03 0.01 0.02 0.01 15.0 25.0 100.0 700.0 0.15 0.25 0.35 0.15 0.25 0.15
```

The example values are arbitrary and are not a clinical
measurement or meaningful patient prediction.

The script returns:

- Predicted class
- Predicted label
- Malignant probability
- Benign probability

## 8. Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Malignant recall
- Confusion matrix
- Number of malignant cases predicted benign

The test set is not used for cross-validation or
model selection.

## 9. Error Analysis

Malignant cases predicted benign are false negatives.

These are important because a malignant case incorrectly
classified as benign may create false reassurance.

Overall accuracy alone is insufficient for screening.

## 10. Trade-off

Increasing malignant recall can increase benign false
alarms, depending on the model and decision threshold.

This trade-off can be monitored using:

- Malignant recall
- Benign specificity
- False negative count
- False positive count
- Confusion matrix

## 11. Limitations

- Educational dataset
- Small sample size
- No clinical validation
- Model performance may vary on external data
- Predictions must not be used as medical diagnoses

## 12. AI Assistance

AI assistance was used to help draft and organize
the implementation and documentation.

The candidate should verify, understand, and be able
to explain all code, preprocessing, evaluation,
model selection, and limitations.
