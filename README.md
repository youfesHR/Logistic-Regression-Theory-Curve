# Logistic Regression — Theory & Curve (Oncology)

## Overview
This repository provides a detailed, portfolio-ready demonstration of **Logistic Regression**, utilizing a synthetically generated oncology (cancer) dataset. The project illustrates the mathematical theory behind logistic regression, maps data through a Sigmoid function, trains a machine learning model, evaluates its performance, and visualizes the results.

## Key Features
- **Synthetic Medical Data Generation**: Simulates patient records with features such as `biomarker_level`, `tumor_size_cm`, `age`, `gene_mutation`, and `smoking` status to calculate the ground-truth probability of a tumor being `malignant`.
- **Logistic Regression Model**: Implements a predictive classification pipeline using `scikit-learn`.
- **Performance Evaluation**: Provides detailed metrics including Accuracy, Precision, Recall, F1-Score, ROC-AUC, and the Confusion Matrix.
- **Visualizations**: 
  - **Sigmoid Curve**: Demonstrates how changing a single feature (`biomarker_level`) shifts the probability of malignancy from 0 to 1, holding other features constant at their medians.
  - **ROC Curve**: Showcases the trade-off between the True Positive Rate and False Positive Rate.

## Dataset
The dataset `data/oncology_synthetic.csv` is dynamically generated during the pipeline execution (500 rows).

**Features:**
- `biomarker_level` (Continuous)
- `tumor_size_cm` (Continuous)
- `age` (Continuous)
- `gene_mutation` (Binary: 0 or 1)
- `smoking` (Binary: 0 or 1)
- `malignant` (Target binary classification: 0 or 1)

## Setup & Running the Code

### Requirements
Ensure you have the required libraries installed:
```bash
pip install -r requirements.txt
```

### Execution
Run the main pipeline to generate the dataset, train the model, evaluate the outputs, and generate vector graphics:
```bash
python src/main.py --rows 500 --seed 42
```

### Outputs
The code evaluates the model, outputs performance metrics to the console, and generates SVG graphics in the `outputs/` folder:
- `outputs/sigmoid_curve.svg`
- `outputs/roc_curve.svg`

## Mathematical Intuition
Logistic regression is used to predict the probability of a binary outcome. It models the log-odds of the target as a linear combination of the features, then applies the Sigmoid function to squash the value between 0 and 1:

$P(Y=1) = \frac{1}{1 + e^{-z}}$

Where $z$ is the linear equation: $z = w_0 + w_1x_1 + w_2x_2 + ... + w_nx_n$

This ensures that regardless of the features' values, the resulting probability is always valid for clinical classifications (bounded between 0 and 1).
