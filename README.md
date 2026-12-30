# Iris Flower Classification

A beginner-friendly machine-learning project that classifies Iris flowers into one of three species using the built-in Iris dataset from scikit-learn and a Random Forest classifier.

## Project workflow

1. Load the Iris dataset from scikit-learn.
2. Separate the input features and target labels.
3. Split the data into training and test sets.
4. Train a Random Forest classifier.
5. Predict the species labels for the test set.
6. Calculate test-set accuracy.

## Tech stack

- Python
- scikit-learn

## Repository contents

| File | Description |
|---|---|
| `iris_classification.py` | Complete training and evaluation script |
| `iris_output.png..png` | Saved project output image |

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

Install scikit-learn and run:

```bash
pip install scikit-learn
python iris_classification.py
```

## Result

The existing project notes report an accuracy of **1.00** for the recorded train/test run. The script currently uses a 20% test split with `random_state=42`, but the Random Forest itself does not yet set a random seed. For reproducible results, set `random_state=42` in `RandomForestClassifier` and report a confusion matrix and classification report as well.

## Future improvements

- Add `random_state` to the classifier for reproducibility.
- Include a confusion matrix and precision, recall, and F1-score.
- Visualize feature distributions and feature importance.
- Add a `requirements.txt` file.
- Explain the three Iris classes and the four input measurements.

## Author

**Bhoomi Jain**  
GitHub: [@bhoomi990](https://github.com/bhoomi990)
