# PlaceMux Task 7 - Baseline Target Feature Engineering

## Objective

The objective of this task is to engineer meaningful features from the Titanic dataset, evaluate their importance, perform a leakage check, and finalize a baseline feature set for machine learning.

## Project Structure

```
placemux-task-7/
│
├── data/
│   └── Titanic-Dataset.csv
│
├── outputs/
│   ├── processed_dataset.csv
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   ├── model_comparison.csv
│   ├── leakage_report.txt
│   └── baseline_feature_set.txt
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   └── leakage_check.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Features Engineered

- FamilySize
- IsAlone
- FarePerPerson
- AgeGroup
- HasCabin

## Leakage Check

The following columns were removed from the final baseline feature set:

- PassengerId
- Name
- Ticket
- Cabin (replaced with HasCabin)

No target leakage or future information was used while engineering features.

## Outputs

The project generates:

- processed_dataset.csv
- feature_importance.csv
- feature_importance.png
- model_comparison.csv
- leakage_report.txt
- baseline_feature_set.txt

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Run

```bash
python main.py
```