import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def train_model(df):

    print("\nTraining Models...")

    baseline_features = [
        "Pclass",
        "Sex",
        "Age",
        "Fare",
        "Embarked",
    ]

    engineered_features = [
        "Pclass",
        "Sex",
        "Age",
        "Fare",
        "Embarked",
        "FamilySize",
        "FarePerPerson",
        "HasCabin",
    ]

    y = df["Survived"]

    X_base = df[baseline_features]

    X_train, X_test, y_train, y_test = train_test_split(
        X_base,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    baseline_model = RandomForestClassifier(random_state=42)

    baseline_model.fit(X_train, y_train)

    baseline_predictions = baseline_model.predict(X_test)

    baseline_accuracy = accuracy_score(
        y_test,
        baseline_predictions,
    )

    X_engineered = df[engineered_features]

    X_train, X_test, y_train, y_test = train_test_split(
        X_engineered,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    engineered_model = RandomForestClassifier(random_state=42)

    engineered_model.fit(X_train, y_train)

    engineered_predictions = engineered_model.predict(X_test)

    engineered_accuracy = accuracy_score(
        y_test,
        engineered_predictions,
    )

    print(f"\nBaseline Accuracy : {baseline_accuracy:.4f}")
    print(f"Engineered Accuracy : {engineered_accuracy:.4f}")

    importance = pd.DataFrame(
        {
            "Feature": engineered_features,
            "Importance": engineered_model.feature_importances_,
        }
    )

    importance = importance.sort_values(
        by="Importance",
        ascending=False,
    )

    os.makedirs("outputs", exist_ok=True)

    importance.to_csv(
        "outputs/feature_importance.csv",
        index=False,
    )

    selected_features = importance[
        importance["Importance"] > 0
    ]["Feature"].tolist()

    removed_features = [
        "PassengerId",
        "Name",
        "Ticket",
        "Cabin",
    ]

    with open(
        "outputs/baseline_feature_set.txt",
        "w",
        encoding="utf-8",
    ) as file:

        file.write("Final Baseline Feature Set\n")
        file.write("=" * 35 + "\n\n")

        file.write("Selected Features:\n\n")

        for feature in selected_features:
            file.write(f"✓ {feature}\n")

        file.write("\n")

        file.write("Removed Features:\n\n")

        for feature in removed_features:
            file.write(f"✗ {feature}\n")

        file.write("\n")

        file.write(
            "Reason:\n"
            "Identifier columns and high-cardinality features "
            "were removed because they do not provide meaningful "
            "predictive information and may introduce noise.\n"
        )

    print("\nTop 5 Important Features\n")
    print(importance.head().to_string(index=False))

    print("\nLeast Important Feature\n")
    print(importance.tail(1).to_string(index=False))

    plt.figure(figsize=(9, 5))

    plt.bar(
        importance["Feature"],
        importance["Importance"],
    )

    plt.xticks(rotation=45)

    plt.xlabel("Features")
    plt.ylabel("Importance")
    plt.title("Feature Importance")

    plt.tight_layout()

    plt.savefig(
        "outputs/feature_importance.png"
    )

    plt.close()

    comparison = pd.DataFrame(
        {
            "Model": [
                "Baseline",
                "Engineered",
            ],
            "Accuracy": [
                baseline_accuracy,
                engineered_accuracy,
            ],
        }
    )

    comparison.to_csv(
        "outputs/model_comparison.csv",
        index=False,
    )

    print("\nOutputs Saved Successfully")

    return engineered_model