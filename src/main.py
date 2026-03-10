import argparse
import os
import random

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def make_synthetic_oncology(n_rows=500, seed=42):
    rng = np.random.default_rng(seed)

    biomarker = rng.normal(70, 20, size=n_rows).clip(10, 140)
    tumor_size = rng.normal(3.2, 1.1, size=n_rows).clip(0.5, 8.0)
    age = rng.normal(55, 12, size=n_rows).clip(18, 90)
    gene_mutation = rng.integers(0, 2, size=n_rows)
    smoking = rng.integers(0, 2, size=n_rows)

    z = (
        -10.5
        + 0.08 * biomarker
        + 0.9 * tumor_size
        + 0.03 * age
        + 1.2 * gene_mutation
        + 0.7 * smoking
    )
    p = sigmoid(z)
    y = rng.binomial(1, p, size=n_rows)

    df = pd.DataFrame(
        {
            "biomarker_level": biomarker,
            "tumor_size_cm": tumor_size,
            "age": age,
            "gene_mutation": gene_mutation,
            "smoking": smoking,
            "malignant": y,
        }
    )

    return df


def plot_sigmoid_curve(model, feature_medians, output_path):
    biomarker_grid = np.linspace(10, 140, 200)

    X_curve = np.column_stack(
        [
            biomarker_grid,
            np.full_like(biomarker_grid, feature_medians["tumor_size_cm"]),
            np.full_like(biomarker_grid, feature_medians["age"]),
            np.full_like(biomarker_grid, feature_medians["gene_mutation"]),
            np.full_like(biomarker_grid, feature_medians["smoking"]),
        ]
    )

    probs = model.predict_proba(X_curve)[:, 1]

    plt.figure(figsize=(7, 4))
    plt.plot(biomarker_grid, probs, color="#2a7f62", linewidth=2)
    plt.title("Sigmoid Curve: Biomarker vs Probability of Malignancy")
    plt.xlabel("Biomarker Level")
    plt.ylabel("Predicted Probability")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_roc_curve(y_true, y_proba, output_path):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="#1b4f72", linewidth=2, label=f"AUC = {auc:.2f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1)
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Logistic regression demo for oncology.")
    parser.add_argument("--output-dir", default="outputs", help="Where to save plots")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--rows", type=int, default=500, help="Number of synthetic rows")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = make_synthetic_oncology(n_rows=args.rows, seed=args.seed)

    data_path = os.path.join("data", "oncology_synthetic.csv")
    os.makedirs("data", exist_ok=True)
    df.to_csv(data_path, index=False)

    X = df[
        ["biomarker_level", "tumor_size_cm", "age", "gene_mutation", "smoking"]
    ].values
    y = df["malignant"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.seed
    )

    model = LogisticRegression(solver="liblinear")
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    test_proba = model.predict_proba(X_test)[:, 1]

    print(f"Dataset: {len(df)} rows, {X.shape[1]} features")
    print(f"Train accuracy: {accuracy_score(y_train, train_pred):.2f}")
    print(f"Test accuracy: {accuracy_score(y_test, test_pred):.2f}")
    print(f"Precision: {precision_score(y_test, test_pred):.2f}")
    print(f"Recall: {recall_score(y_test, test_pred):.2f}")
    print(f"F1: {f1_score(y_test, test_pred):.2f}")
    print(f"ROC AUC: {roc_auc_score(y_test, test_proba):.2f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, test_pred))

    medians = df[
        ["biomarker_level", "tumor_size_cm", "age", "gene_mutation", "smoking"]
    ].median()
    feature_medians = {
        "biomarker_level": medians["biomarker_level"],
        "tumor_size_cm": medians["tumor_size_cm"],
        "age": medians["age"],
        "gene_mutation": round(medians["gene_mutation"]),
        "smoking": round(medians["smoking"]),
    }

    plot_sigmoid_curve(
        model,
        feature_medians,
        os.path.join(args.output_dir, "sigmoid_curve.svg"),
    )
    plot_roc_curve(
        y_test,
        test_proba,
        os.path.join(args.output_dir, "roc_curve.svg"),
    )


if __name__ == "__main__":
    main()
