import os

from src.preprocessing import (
    load_dataset,
    validate_dataset,
    check_target,
    preprocess_data,
)

from src.feature_engineering import engineer_features
from src.train import train_model
from src.leakage_check import leakage_check


def main():

    print("=" * 55)
    print("PlaceMux Task 7 - Baseline Target Feature Engineering")
    print("=" * 55)

    df = load_dataset("data/Titanic-Dataset.csv")

    validate_dataset(df)

    check_target(df)

    df = preprocess_data(df)

    df = engineer_features(df)

    os.makedirs("outputs", exist_ok=True)

    df.to_csv(
        "outputs/processed_dataset.csv",
        index=False,
    )

    print("\nProcessed Dataset Saved Successfully")

    train_model(df)

    leakage_check()

    print("\nFinal Baseline Feature Set")

    baseline_features = [
        "Pclass",
        "Sex",
        "Age",
        "Fare",
        "Embarked",
        "FamilySize",
        "FarePerPerson",
        "HasCabin",
    ]

    for feature in baseline_features:
        print(f" {feature}")

    print("\nRemoved Features")
    print("PassengerId")
    print("Name")
    print("Ticket")
    print("Cabin (Replaced with HasCabin)")

    print("\nTask 7 Completed Successfully")


if __name__ == "__main__":
    main()