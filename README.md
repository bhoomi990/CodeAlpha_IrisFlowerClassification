# Iris Flower Classification

A reproducible machine-learning project that classifies Iris flowers into three species using the built-in Iris dataset from scikit-learn and a Random Forest classifier.

## Project workflow

1. Load the Iris dataset from scikit-learn.
2. Split the observations into stratified training and test sets.
3. Train a Random Forest classifier with a fixed random seed.
4. Evaluate predictions with accuracy and a classification report.
5. Save a confusion matrix and feature-importance chart.

## Tech stack

Python · pandas · scikit-learn · Matplotlib

## Project structure

| File / folder | Purpose |
|---|---|
| `iris_classification.py` | Reproducible training and evaluation script |
| `requirements.txt` | Python dependencies |
| `outputs/confusion_matrix.png` | Generated confusion matrix |
| `outputs/feature_importance.png` | Generated feature-importance chart |
| `iris_output.png..png` | Previously committed output image |

The `outputs/` charts are generated when you run the script.

## Run locally

```bash
git clone https://github.com/bhoomi990/CodeAlpha_IrisFlowerClassification.git
cd CodeAlpha_IrisFlowerClassification
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies and run:

```bash
pip install -r requirements.txt
python iris_classification.py
```

## Evaluation

The script prints test accuracy and a per-class precision, recall, and F1-score report. It also saves:

- A confusion matrix to inspect correct and incorrect classifications.
- A feature-importance chart showing the relative contribution of the four measurements in the fitted Random Forest.

The train/test split is stratified and uses `random_state=42`; the classifier also uses a fixed random seed for reproducibility.

## Author

**Bhoomi Jain** · [GitHub](https://github.com/bhoomi990)
