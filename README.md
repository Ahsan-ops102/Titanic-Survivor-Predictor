# Titanic Survivor Predictor

A classification project that predicts passenger survival from the Titanic passenger manifest. The notebook covers exploratory analysis, missing-value handling, feature engineering, model comparison, cross-validation, hyperparameter tuning, and reusable model export.

## Workflow

- Explore survival by sex, passenger class, age, fare, and family composition.
- Fill missing embarkation and age values with group-aware strategies.
- Engineer cabin availability, title, family size, and solo-traveler features.
- Encode categorical variables and standardize model inputs.
- Compare logistic regression, decision tree, random forest, SVM, and KNN.
- Validate the candidates with five-fold cross-validation.
- Tune random forest and SVM with grid search and evaluate the best on a held-out test set.
- Export the selected classifier and standard scaler.

## Dataset

`Titanic-Dataset.csv` contains 891 passenger records. The target is `Survived`; the source fields include ticket class, name, sex, age, siblings/spouses, parents/children, ticket, fare, cabin, and embarkation port.

## Repository contents

| File | Purpose |
| --- | --- |
| `Titanic-Predictor.ipynb` | Full feature-engineering and model-selection workflow |
| `Titanic-Dataset.csv` | Passenger dataset |
| `titanic_model.pkl` | Exported final classifier |
| `titanic_scaler.pkl` | Exported standard scaler |
| `PROJECT_NOTEBOOK_EXPLAINED_FOR_5YO.txt` | Plain-language walkthrough of the notebook |

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install jupyter numpy pandas matplotlib scikit-learn joblib
jupyter lab Titanic-Predictor.ipynb
```

New inference records must reproduce the notebook's feature engineering and final encoded column order before scaling and prediction.
