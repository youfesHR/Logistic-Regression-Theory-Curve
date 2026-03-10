# Logistic Regression — Theory & Curve (Oncology)

A compact, portfolio-ready project that explains logistic regression in a healthcare (oncology) context and generates the key curves that make the model intuitive. The example predicts whether a tumor is malignant based on simple clinical features.

## Why Logistic Regression
Logistic regression converts a linear score into a probability using the sigmoid function.

- Linear score: `z = b0 + b1*x1 + b2*x2 + ...`
- Probability: `p = 1 / (1 + e^(-z))`

That probability `p` is bounded between 0 and 1 and can be interpreted as risk.

## What This Project Shows
- A clean oncology-themed dataset (synthetic)
- A trained logistic regression model
- The sigmoid curve (probability vs biomarker)
- A ROC curve to visualize classification tradeoffs
- Clear metrics: accuracy, precision, recall, F1, ROC AUC

## Project Structure
- `src/main.py` training + plots
- `data/oncology_synthetic.csv` small sample dataset (synthetic)
- `outputs/` generated curves and sample output

## Usage
1. Create and activate a virtual environment
2. Install dependencies
3. Run the script

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src\main.py --output-dir outputs
```

## Sample Console Output
Your numbers will vary slightly because the data is synthetic.

```
Dataset: 500 rows, 5 features
Train accuracy: 0.86
Test accuracy: 0.84
Precision: 0.83
Recall: 0.81
F1: 0.82
ROC AUC: 0.90
Confusion matrix:
[[123  18]
 [ 22  87]]
```

## Sample Curves (Illustrative)
These are example plots to show what the outputs look like. Run the script to generate real plots.

Sigmoid Curve

![Sigmoid curve](outputs/sigmoid_curve.svg)

ROC Curve

![ROC curve](outputs/roc_curve.svg)

## How To Interpret The Curve In Oncology
- Low `z` scores mean low probability of malignancy.
- High `z` scores mean high probability of malignancy.
- The steep middle region is where small biomarker changes cause large risk shifts.

## Notes
This project uses synthetic data only. It is not for clinical use.
